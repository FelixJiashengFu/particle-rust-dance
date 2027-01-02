//! Velocity Verlet and BAOAB with a double-precision working state.
use super::search::Geometry;
use super::sums::total;
use super::F64Sim;
use crate::cpu_sim::brush::{apply_brush_particle, BrushParams};
use crate::cpu_sim::parallel::for_each_mut;
use crate::cpu_sim::shared_dynamics::{
    apply_boundary_real, apply_langevin_kick, berendsen_scale, clamp_vec3_finite_real,
    langevin_bath_factors, velocity_rescale_step, wrap_axis,
};
use crate::dynamics::{books_energy, removes_drift_at};
use crate::potentials::{derive_rng_seed, step_rng_key};
use crate::{BoundaryMode, BrushMode, BrushState, IntegratorMode, ParticleF64, ThermostatMode};
use glam::{DVec3, Vec3};

#[derive(Copy, Clone)]
struct Step {
    geom: Geometry,
    dt: f64,
    max_v: f64,
    target: f64,
    damping: f64,
    variance: f64,
    noise_key: u32,
    baoab: bool,
    brush_center: DVec3,
    brush_params: BrushParams<f64>,
}

impl Step {
    fn bath(self, p: &mut ParticleF64, stream: u32) {
        apply_langevin_kick(
            &mut p.velocity,
            1.0 / p.mass,
            self.damping,
            self.variance,
            p.id ^ self.noise_key ^ stream,
            self.geom.axes == 3,
        );
    }

    fn drift(self, p: &mut ParticleF64) {
        p.velocity += p.force * (0.5 * self.dt / p.mass);
        let displacement = if self.baoab {
            let before = clamp_vec3_finite_real(p.velocity, self.max_v);
            p.velocity = before;
            self.bath(p, 0);
            p.velocity = clamp_vec3_finite_real(p.velocity, self.max_v);
            (before + p.velocity) * (self.dt * 0.5)
        } else {
            p.velocity * self.dt
        };
        p.position += displacement;
        p.unwrapped += displacement;
        apply_boundary_real(
            &mut p.position,
            &mut p.velocity,
            &mut p.unwrapped,
            self.geom.boundary,
            self.geom.edges.to_array(),
            self.geom.axes == 3,
        );
    }

    fn apply_brush(self, p: &mut ParticleF64) {
        if self.brush_params.mode == BrushMode::Off || self.brush_params.radius <= 1e-4 {
            return;
        }
        let r = self.geom.difference(p.position, self.brush_center);
        apply_brush_particle(
            self.brush_params,
            r,
            p.mass,
            p.id,
            &mut p.velocity,
            &mut p.force,
        );
    }
}

// Yoshida's symmetric fourth-order composition. The three weights sum to
// one and their cubes sum to zero, cancelling the cubic local error of
// velocity Verlet. Only the outer step advances the public clock.
const W: f64 = 1.351_207_191_959_657_8; // 1 / (2 - cbrt(2))
const FOURTH_ORDER: [f64; 3] = [W, 1.0 - 2.0 * W, W];

fn prepared_brush_center(brush: BrushState, geom: Geometry) -> DVec3 {
    let mut center = Vec3::from_array(brush.position).as_dvec3();
    if geom.axes == 2 {
        center.z = 0.0;
    }
    if geom.boundary == BoundaryMode::Periodic {
        for k in 0..geom.axes {
            center[k] = wrap_axis(center[k], geom.edges[k]);
        }
    }
    center
}

impl F64Sim {
    pub(super) fn precise_step(&mut self) {
        let (v2, strength) = self.effective_target_thermostat();
        let cfg = &self.effective_config;
        let s = &cfg.simulation;
        let dt = f64::from(s.dt);
        let fourth = self.engine == crate::CpuEngine::Yoshida4;
        let engine = &mut self.precision;
        let target = f64::from(v2.max(0.0)) / engine.geom.axes as f64;
        let (damping, variance) = langevin_bath_factors(f64::from(s.langevin_gamma), dt, target);
        let noise_key = step_rng_key(derive_rng_seed(self.seed), self.step)
            ^ (self.step as u32).wrapping_mul(747_796_405);
        let max_f = f64::from(s.max_force.max(1e-3));
        let step = Step {
            geom: engine.geom,
            dt,
            max_v: f64::from(s.max_velocity.max(1e-4)),
            target,
            damping,
            variance,
            noise_key,
            baoab: s.integrator == IntegratorMode::Langevin,
            brush_center: prepared_brush_center(self.brush, engine.geom),
            brush_params: BrushParams::new(self.brush, dt, max_f, noise_key, engine.geom.axes == 3),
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
                    let scale = berendsen_scale(dt, f64::from(strength), f64::from(v2), mean);
                    for_each_mut(particles, 1024, |p| p.velocity *= scale);
                }
                ThermostatMode::Langevin => {
                    for_each_mut(particles, 512, |p| step.bath(p, 0x517c_c1b7));
                }
                ThermostatMode::VelocityRescale => {
                    let [ke] = total(particles, &|p| [0.5 * p.mass * p.velocity.length_squared()]);
                    let (delta, change) = velocity_rescale_step(
                        self.seed,
                        self.step,
                        cfg,
                        particles.len(),
                        step.target,
                        dt,
                        ke,
                    );
                    for_each_mut(particles, 1024, |p| p.velocity += p.velocity * change);
                    self.dynamics.exchange.thermostat.add(delta * ke);
                }
                _ => {}
            }
        }
        for_each_mut(particles, 1024, |p| {
            p.velocity = clamp_vec3_finite_real(p.velocity, step.max_v)
        });
        self.step = self.step.saturating_add(1);
        self.sim_time += dt;
    }
}
