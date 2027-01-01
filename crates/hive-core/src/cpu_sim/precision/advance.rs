//! Velocity Verlet and BAOAB with a double-precision working state.
use super::forces::capped;
use super::search::Geometry;
use super::sums::total;
use super::CpuSimulation;
use crate::cpu_sim::parallel::for_each_mut;
use crate::dynamics::{
    books_energy, degrees_of_freedom, removes_drift_at, rescale_factor, RescaleDraw,
};
use crate::potentials::{derive_rng_seed, pcg_hash, step_rng_key};
use crate::{BoundaryMode, BrushMode, BrushState, IntegratorMode, ParticleF64, ThermostatMode};
use glam::{DVec3, Vec3};

pub(super) fn wrap(x: f64, edge: f64) -> f64 {
    if (0.0..edge).contains(&x) {
        return x;
    }
    let y = x.rem_euclid(edge);
    if y < edge {
        y
    } else {
        0.0
    }
}

fn boundary(p: &mut ParticleF64, geom: Geometry) {
    for k in 0..geom.axes {
        let edge = geom.edges[k];
        let x = p.position[k];
        match geom.boundary {
            BoundaryMode::Periodic => p.position[k] = wrap(x, edge),
            BoundaryMode::Reflect => {
                if x <= 0.0 || x >= edge {
                    let phase = x.abs() % (2.0 * edge);
                    let (pos, vel) = if phase >= edge {
                        (2.0 * edge - phase, -p.velocity[k].abs())
                    } else {
                        (phase, p.velocity[k].abs())
                    };
                    p.position[k] = pos.clamp(1e-5, edge - 1e-5);
                    p.velocity[k] = vel;
                }
            }
            BoundaryMode::SoftWall => p.position[k] = x.clamp(1e-4, (edge - 1e-4).max(1e-4)),
        }
    }
    if geom.boundary != BoundaryMode::Periodic {
        p.unwrapped = p.position;
    }
}

#[derive(Copy, Clone)]
struct Step {
    geom: Geometry,
    dt: f64,
    max_v: f64,
    max_f: f64,
    target: f64,
    damping: f64,
    variance: f64,
    noise_key: u32,
    baoab: bool,
    brush: BrushState,
}

impl Step {
    fn random(self, p: &ParticleF64, stream: u32) -> DVec3 {
        // Use the same PCG streams as the other engines. Midpoints stay
        // strictly inside (0,1) and keep every random bit for Box-Muller.
        let uniform = |key| (f64::from(pcg_hash(key)) + 0.5) / 4_294_967_296.0;
        let normals = |a, b| {
            let radius = (-2.0 * uniform(a).ln()).sqrt();
            let (s, c) = (std::f64::consts::TAU * uniform(b)).sin_cos();
            [radius * c, radius * s]
        };
        let a = pcg_hash(p.id ^ self.noise_key ^ stream);
        let b = pcg_hash(a ^ 0x9e37_79b9);
        let [x, y] = normals(a, b);
        let z = if self.geom.axes == 3 {
            let c = pcg_hash(b ^ 0x85eb_ca6b);
            normals(c, pcg_hash(c ^ 0xc2b2_ae35))[0]
        } else {
            0.0
        };
        DVec3::new(x, y, z)
    }

    fn bath(self, p: &mut ParticleF64, stream: u32) {
        let amplitude = (self.variance / p.mass).sqrt();
        p.velocity = p.velocity * self.damping + self.random(p, stream) * amplitude;
    }

    fn drift(self, p: &mut ParticleF64) {
        p.velocity += p.force * (0.5 * self.dt / p.mass);
        let displacement = if self.baoab {
            let before = capped(p.velocity, self.max_v);
            p.velocity = before;
            self.bath(p, 0);
            p.velocity = capped(p.velocity, self.max_v);
            (before + p.velocity) * (self.dt * 0.5)
        } else {
            p.velocity * self.dt
        };
        p.position += displacement;
        p.unwrapped += displacement;
        boundary(p, self.geom);
    }

    fn apply_brush(self, p: &mut ParticleF64) {
        let b = self.brush;
        if b.mode == BrushMode::Off || b.radius <= 1e-4 {
            return;
        }
        let mut center = Vec3::from_array(b.position).as_dvec3();
        let mut axis = Vec3::from_array(b.direction).as_dvec3();
        if self.geom.axes == 2 {
            center.z = 0.;
        }
        axis = if self.geom.axes == 3 && axis.length_squared() >= 1e-6 {
            axis.normalize()
        } else {
            DVec3::Z
        };
        if self.geom.boundary == BoundaryMode::Periodic {
            for k in 0..self.geom.axes {
                center[k] = wrap(center[k], self.geom.edges[k]);
            }
        }
        let r = self.geom.difference(p.position, center);
        let radius = f64::from(b.radius);
        if r.length_squared() >= radius * radius {
            return;
        }
        let d = r.length().max(1e-3);
        let strength = f64::from(b.strength) * (1.0 - d / radius);
        let push = r * (p.mass * strength / d);
        match b.mode {
            BrushMode::Attract => p.force -= push,
            BrushMode::Repel => p.force += push,
            BrushMode::Vortex => p.force += axis.cross(push),
            BrushMode::Heat => {
                p.velocity +=
                    self.random(p, 0x41c6_4e6d) * (strength * self.dt.max(1e-5).sqrt() * 0.4)
            }
            BrushMode::Freeze => p.velocity *= 1.0 - (strength * self.dt * 2.0).clamp(0.0, 0.95),
            BrushMode::Off => {}
        }
        p.force = capped(p.force, self.max_f);
    }
}

// Yoshida's symmetric fourth-order composition. The three weights sum to
// one and their cubes sum to zero, cancelling the cubic local error of
// velocity Verlet. Only the outer step advances the public clock.
const W: f64 = 1.351_207_191_959_657_8; // 1 / (2 - cbrt(2))
const FOURTH_ORDER: [f64; 3] = [W, 1.0 - 2.0 * W, W];

impl CpuSimulation {
    pub(in crate::cpu_sim) fn precise_step(&mut self) {
        let (v2, strength) = self.effective_target_thermostat();
        let cfg = &self.effective_config;
        let s = &cfg.simulation;
        let dt = f64::from(s.dt);
        let fourth = self.engine() == crate::CpuEngine::Yoshida4;
        let engine = self.precise.as_mut().expect("cpu-f64 state");
        let gamma_dt = (f64::from(s.langevin_gamma) * dt).clamp(0., 40.);
        let target = f64::from(v2.max(0.0)) / engine.geom.axes as f64;
        let step = Step {
            geom: engine.geom,
            dt,
            max_v: f64::from(s.max_velocity.max(1e-4)),
            max_f: f64::from(s.max_force.max(1e-3)),
            target,
            damping: (-gamma_dt).exp(),
            // 1-exp(-2 γ dt) loses all significant digits at very small time steps.
            variance: -(-2.0 * gamma_dt).exp_m1() * target,
            noise_key: step_rng_key(derive_rng_seed(self.seed), self.step)
                ^ (self.step as u32).wrapping_mul(747_796_405),
            baoab: s.integrator == IntegratorMode::Langevin,
            brush: self.brush,
        };
        let weights: &[f64] = if fourth { &FOURTH_ORDER } else { &[1.0] };
        for (stage, &weight) in weights.iter().enumerate() {
            let part = Step {
                dt: weight * dt,
                ..step
            };
            for_each_mut(&mut engine.state.particles, 512, |p| part.drift(p));
            engine.compute(cfg, &self.species_gpu, self.far_field.as_mut());
            let last = stage + 1 == weights.len();
            for_each_mut(&mut engine.state.particles, 1024, |p| {
                if last {
                    step.apply_brush(p);
                }
                p.velocity += p.force * (0.5 * part.dt / p.mass);
            });
        }
        self.last_virial = engine.state.virial as f32;
        let particles = &mut engine.state.particles;
        if !step.baoab {
            if removes_drift_at(cfg, self.step.saturating_add(1)) {
                let [mass, x, y, z] = total(particles, &|p| {
                    let v = p.velocity * p.mass;
                    [p.mass, v.x, v.y, v.z]
                });
                let drift = DVec3::new(x, y, z) / mass;
                for_each_mut(particles, 1024, |p| p.velocity -= drift);
                if books_energy(cfg) {
                    self.dynamics
                        .exchange
                        .drift_removal
                        .add(-0.5 * mass * drift.length_squared());
                }
            }
            match s.thermostat {
                ThermostatMode::Berendsen if strength > 0.0 => {
                    let [sum] = total(particles, &|p| [p.velocity.length_squared()]);
                    let mean = sum / particles.len() as f64;
                    let scale = (1.0
                        + dt * f64::from(strength) * (f64::from(v2) / mean.max(0.1) - 1.0))
                        .max(0.01)
                        .sqrt();
                    for_each_mut(particles, 1024, |p| p.velocity *= scale);
                }
                ThermostatMode::Langevin => {
                    for_each_mut(particles, 512, |p| step.bath(p, 0x517c_c1b7));
                }
                ThermostatMode::VelocityRescale => {
                    let [ke] = total(particles, &|p| [0.5 * p.mass * p.velocity.length_squared()]);
                    let draw = RescaleDraw::new(
                        derive_rng_seed(self.seed),
                        self.step,
                        degrees_of_freedom(cfg, particles.len()),
                        step.target,
                        dt,
                        s.thermostat_tau.into(),
                    );
                    let delta = draw.delta(ke);
                    let change = rescale_factor(delta);
                    for_each_mut(particles, 1024, |p| p.velocity += p.velocity * change);
                    self.dynamics.exchange.thermostat.add(delta * ke);
                }
                _ => {}
            }
        }
        for_each_mut(particles, 1024, |p| {
            p.velocity = capped(p.velocity, step.max_v)
        });
        self.step = self.step.saturating_add(1);
        self.sim_time += dt;
    }
}
