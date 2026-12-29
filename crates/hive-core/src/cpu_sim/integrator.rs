#![forbid(unsafe_code)]

use super::parallel::{for_each_mut, for_each_pair_mut};
use glam::Vec3;
use rayon::prelude::*;

use crate::config::{BoundaryMode, IntegratorMode, ThermostatMode};
use crate::fire::FireMove;
use crate::gpu_types::{AuxParticleGpu, ParticleGpu, SpeciesGpu};
use crate::potentials::rotate_drift;
use crate::potentials::{derive_rng_seed, rand_normal3, step_rng_key, SOFT_WALL_CLAMP_EPS};

use super::ordered_sum::ordered_sum;
use super::{clamp_vec3_finite, sanitize_vec3, CpuSimulation};

mod compensated;

const VELOCITY_GRAIN: usize = 2048;
const DRIFT_GRAIN: usize = 512;

#[inline]
fn wrap(x: f32, edge: f32) -> f32 {
    if x >= 0.0 && x < edge {
        x
    } else {
        x.rem_euclid(edge)
    }
}

#[derive(Copy, Clone)]
struct StepParams {
    dt: f32,
    is_3d: bool,
    boundary: BoundaryMode,
    integrator: IntegratorMode,
    thermostat: ThermostatMode,
    box_arr: [f32; 3],
    target_v2: f32,
    target_strength: f32,
    dof_per_particle: f32,
    target_kt: f32,
    c1: f32,
    step_idx: u32,
    rng_key: u32,
    max_vel: f32,
    min_grid_size: f32,
    search: FireMove,
}

#[inline]
fn reflect_axis(position: f32, velocity: f32, size: f32) -> (f32, f32) {
    let size = size.max(1e-3);
    let (position, velocity) = if !(position <= 0.0 || position >= size) {
        (position, velocity)
    } else if position.is_infinite() {
        (0.0, -velocity.abs())
    } else {
        let mut phase = position.abs();
        // Only multiple-crossing steps need a remainder. This comparison also
        // keeps 2*size finite for an overshoot in a very large box.
        if phase - size >= size {
            phase %= 2.0 * size;
        }
        if phase >= size {
            (size - (phase - size), -velocity.abs())
        } else {
            (phase, velocity.abs())
        }
    };
    (position.clamp(1e-5, size - 1e-5), velocity)
}

#[inline]
fn apply_boundary(
    pos: &mut Vec3,
    vel: &mut Vec3,
    unwrapped: &mut Vec3,
    boundary: BoundaryMode,
    box_arr: [f32; 3],
    is_3d: bool,
) {
    match boundary {
        BoundaryMode::Periodic => {
            pos.x = wrap(pos.x, box_arr[0]);
            pos.y = wrap(pos.y, box_arr[1]);
            if is_3d {
                pos.z = wrap(pos.z, box_arr[2]);
            }
        }
        BoundaryMode::SoftWall => {
            let eps = SOFT_WALL_CLAMP_EPS;
            pos.x = pos.x.clamp(eps, (box_arr[0] - eps).max(eps));
            pos.y = pos.y.clamp(eps, (box_arr[1] - eps).max(eps));
            if is_3d {
                pos.z = pos.z.clamp(eps, (box_arr[2] - eps).max(eps));
            }
            *unwrapped = *pos;
        }
        BoundaryMode::Reflect => {
            for axis in 0..if is_3d { 3 } else { 2 } {
                (pos[axis], vel[axis]) = reflect_axis(pos[axis], vel[axis], box_arr[axis]);
            }
            *unwrapped = *pos;
        }
    }
}

impl CpuSimulation {
    fn build_step_params(&self) -> StepParams {
        let cfg = &self.effective_config;
        let dt = cfg.simulation.dt;
        let is_3d = cfg.simulation.three_dimensions;
        let (target_v2, target_strength) = self.effective_target_thermostat();
        let dof_per_particle = if is_3d { 3.0 } else { 2.0 };
        let target_kt = (target_v2 / dof_per_particle).max(0.0);
        let gamma = cfg.simulation.langevin_gamma.max(0.0);
        StepParams {
            dt,
            is_3d,
            boundary: cfg.simulation.boundary,
            integrator: cfg.simulation.integrator,
            thermostat: cfg.simulation.thermostat,
            box_arr: cfg.simulation.size.as_array(is_3d),
            target_v2,
            target_strength,
            dof_per_particle,
            target_kt,
            c1: (-(gamma * dt).clamp(0.0, 40.0)).exp(),
            step_idx: self.step as u32,
            rng_key: step_rng_key(derive_rng_seed(self.seed), self.step),
            max_vel: cfg.simulation.max_velocity.max(1e-3),
            min_grid_size: cfg.simulation.min_grid_size,
            search: FireMove::default(),
        }
    }

    pub(super) fn single_step(&mut self) {
        let mut params = self.build_step_params();
        if params.integrator == IntegratorMode::Fire {
            let Some(search) = self.next_search_step() else {
                // The final configuration keeps its forces as well.
                self.step = self.step.saturating_add(1);
                self.sim_time += params.dt as f64;
                return;
            };
            params.search = search;
        }

        // Stage 1: Half-step / position integration & boundary enforcement
        self.integrate_positions_and_boundaries(params);

        self.update_grid();
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();
        if self.brush.mode != super::BrushMode::Off {
            self.apply_brush(params.rng_key, params.step_idx);
        }

        // Stage 2: Second velocity half-step, thermostat, and velocity clamp
        if params.integrator != IntegratorMode::Fire {
            self.complete_velocity_half_step(params);
            if params.integrator == IntegratorMode::VelocityVerlet {
                self.remove_drift_if_due();
                self.apply_thermostat(params);
            }
            let max_v = self.effective_config.simulation.max_velocity.max(1e-4);
            self.clamp_velocities(max_v);
        }

        self.step = self.step.saturating_add(1);
        self.sim_time += params.dt as f64;

        // Spontaneous conversions and proximity pair reactions
        if self
            .effective_config
            .should_run_reactions_at_step(self.step)
            && self.has_reactions()
        {
            if self.neighbors.is_some() {
                // Partners are drawn in storage order, which must not depend on the last build.
                self.rebuild_grid();
            }
            if !self.apply_reactions() {
                return;
            }
            if self.neighbors.is_some() {
                // The stored pairs were chosen with the cutoffs of the former species.
                self.rebuild_grid();
            }
            // The next half-kick and snapshot must use forces for the new species.
            self.last_virial = self.compute_all_forces();
        }
    }

    fn integrate_positions_and_boundaries(&mut self, p: StepParams) {
        let fields = if self.effective_config.simulation.magnetic_rotation {
            self.species_gpu.as_slice()
        } else {
            &[]
        };
        let (aux, residuals) = self.aux.split_at_mut(self.particles.len());
        if residuals.is_empty() {
            for_each_pair_mut(&mut self.particles, aux, DRIFT_GRAIN, |(part, a)| {
                Self::drift_particle(part, a, None, p, fields);
            });
        } else if aux.len() < 2 * DRIFT_GRAIN || rayon::current_num_threads() == 1 {
            for ((part, a), errors) in self
                .particles
                .iter_mut()
                .zip(aux)
                .zip(residuals.as_chunks_mut::<2>().0)
            {
                Self::drift_particle(part, a, Some(errors), p, fields);
            }
        } else {
            self.particles
                .par_iter_mut()
                .zip(aux.par_iter_mut())
                .zip(residuals.par_chunks_exact_mut(2))
                .with_min_len(DRIFT_GRAIN)
                .for_each(|((part, a), errors)| {
                    Self::drift_particle(part, a, Some(errors), p, fields)
                });
        }
    }

    #[inline(always)]
    fn drift_particle(
        part: &mut ParticleGpu,
        aux: &mut AuxParticleGpu,
        residuals: Option<&mut [AuxParticleGpu]>,
        p: StepParams,
        fields: &[SpeciesGpu],
    ) {
        let field = fields
            .get(part.type_id() as usize)
            .and_then(SpeciesGpu::rotation_field);
        let mut pos = Vec3::new(part.pos_radius[0], part.pos_radius[1], part.pos_radius[2]);
        let mut vel = sanitize_vec3(Vec3::new(
            part.vel_inv_mass[0],
            part.vel_inv_mass[1],
            part.vel_inv_mass[2],
        ));
        let inv_mass = part.vel_inv_mass[3];
        let force = sanitize_vec3(Vec3::new(
            part.force_pot[0],
            part.force_pot[1],
            part.force_pot[2],
        ));
        let acc = force * inv_mass;
        let old_pos = pos;
        // Accumulate the two BAOAB drifts before adding either to a large coordinate.
        if residuals.is_some() {
            pos = Vec3::ZERO;
        }

        match p.integrator {
            IntegratorMode::VelocityVerlet => {
                vel += acc * (0.5 * p.dt);
                pos += rotate_drift(&mut vel, p.dt, inv_mass, field);
            }
            IntegratorMode::Langevin => {
                // BAOAB: B (half) -> A (half) -> O -> A (half)
                vel += acc * (0.5 * p.dt);
                vel = clamp_vec3_finite(vel, p.max_vel);
                pos += rotate_drift(&mut vel, 0.5 * p.dt, inv_mass, field);
                let sigma_v = ((1.0 - p.c1 * p.c1) * p.target_kt * inv_mass)
                    .max(0.0)
                    .sqrt();
                let noise = rand_normal3(
                    part.meta[1] ^ p.step_idx.wrapping_mul(747_796_405) ^ p.rng_key,
                    p.is_3d,
                );
                vel = vel * p.c1 + noise * sigma_v;
                vel = clamp_vec3_finite(vel, p.max_vel);
                if !p.is_3d {
                    vel.z = 0.0;
                }
                pos += rotate_drift(&mut vel, 0.5 * p.dt, inv_mass, field);
            }
            IntegratorMode::Minimize => {
                let max_disp = (p.max_vel * p.dt).min(p.min_grid_size * 0.25);
                let disp = clamp_vec3_finite(acc * p.dt, max_disp);
                pos += disp;
                vel = Vec3::ZERO;
            }
            IntegratorMode::Fire => {
                let FireMove { keep, push, dt, .. } = p.search;
                pos -= vel * p.search.back;
                vel = vel * keep + force * push;
                let step = vel * dt;
                let capped = clamp_vec3_finite(step, p.search.max_step);
                if capped != step {
                    // The next step then knows the speed that was used.
                    vel = capped / dt;
                }
                pos += capped;
            }
        }

        if !p.is_3d {
            pos.z = 0.0;
            vel.z = 0.0;
        }

        let mut unwrapped = Vec3::from_slice(&aux.unwrapped_local);
        if let Some(errors) = residuals {
            compensated::advance(p, old_pos, &mut pos, &mut vel, &mut unwrapped, errors);
        } else {
            unwrapped += pos - old_pos;
            apply_boundary(
                &mut pos,
                &mut vel,
                &mut unwrapped,
                p.boundary,
                p.box_arr,
                p.is_3d,
            );
        }

        part.pos_radius[0] = pos.x;
        part.pos_radius[1] = pos.y;
        part.pos_radius[2] = pos.z;
        part.vel_inv_mass[0] = vel.x;
        part.vel_inv_mass[1] = vel.y;
        part.vel_inv_mass[2] = vel.z;
        aux.unwrapped_local[0] = unwrapped.x;
        aux.unwrapped_local[1] = unwrapped.y;
        aux.unwrapped_local[2] = unwrapped.z;
    }

    fn complete_velocity_half_step(&mut self, params: StepParams) {
        for_each_mut(&mut self.particles, VELOCITY_GRAIN, |p| {
            let mut vel = sanitize_vec3(Vec3::new(
                p.vel_inv_mass[0],
                p.vel_inv_mass[1],
                p.vel_inv_mass[2],
            ));
            let inv_mass = p.vel_inv_mass[3];
            let force = sanitize_vec3(Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]));
            match params.integrator {
                IntegratorMode::VelocityVerlet | IntegratorMode::Langevin => {
                    vel += force * (inv_mass * 0.5 * params.dt);
                }
                IntegratorMode::Minimize | IntegratorMode::Fire => {
                    vel = Vec3::ZERO;
                }
            }
            if !params.is_3d {
                vel.z = 0.0;
            }
            p.vel_inv_mass[0] = vel.x;
            p.vel_inv_mass[1] = vel.y;
            p.vel_inv_mass[2] = vel.z;
        });
    }

    fn apply_thermostat(&mut self, params: StepParams) {
        match params.thermostat {
            ThermostatMode::None => {}
            ThermostatMode::Berendsen => self.apply_berendsen_thermostat(params),
            ThermostatMode::Langevin => self.apply_langevin_thermostat(params),
            ThermostatMode::NoseHoover => self.apply_nose_hoover_thermostat(params),
            ThermostatMode::VelocityRescale => {
                self.apply_velocity_rescaling(params.dt, params.target_kt);
            }
        }
    }

    /// Sum over the particles with a finite `term`, and how many these are.
    fn sum_finite(&self, term: impl Fn(&ParticleGpu) -> f64 + Sync) -> [f64; 2] {
        if self.neighbors.is_some() {
            return super::exact::total(&self.particles, |p| {
                let value = term(p);
                [value, f64::from(u8::from(value.is_finite()))]
            });
        }
        ordered_sum(0..self.particles.len(), &|| (), &|(), i| {
            let value = term(&self.particles[i]);
            if value.is_finite() {
                [value, 1.0]
            } else {
                [0.0, 0.0]
            }
        })
    }

    fn apply_berendsen_thermostat(&mut self, params: StepParams) {
        if params.target_strength <= 0.0 {
            return;
        }
        let [sum_v2, finite_count] = self.sum_finite(speed_squared);
        if !(sum_v2.is_finite() && finite_count > 0.0) {
            return;
        }
        let avg_v2 = (sum_v2 / finite_count) as f32;
        if !avg_v2.is_finite() {
            return;
        }
        let factor = (1.0
            + (params.dt * params.target_strength) * (params.target_v2 / avg_v2.max(0.1) - 1.0))
            .max(0.01)
            .sqrt();
        if factor.is_finite() {
            let is_3d = params.is_3d;
            for_each_mut(&mut self.particles, VELOCITY_GRAIN, |p| {
                p.vel_inv_mass[0] *= factor;
                p.vel_inv_mass[1] *= factor;
                if is_3d {
                    p.vel_inv_mass[2] *= factor;
                }
            });
        }
    }

    fn apply_langevin_thermostat(&mut self, params: StepParams) {
        for_each_mut(&mut self.particles, DRIFT_GRAIN, |p| {
            let inv_mass = p.vel_inv_mass[3];
            let sigma_v = ((1.0 - params.c1 * params.c1) * params.target_kt * inv_mass)
                .max(0.0)
                .sqrt();
            let noise = rand_normal3(
                p.meta[1]
                    ^ params.step_idx.wrapping_mul(747_796_405)
                    ^ params.rng_key
                    ^ 0x517c_c1b7,
                params.is_3d,
            );
            let mut vel = Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
            vel = vel * params.c1 + noise * sigma_v;
            if !params.is_3d {
                vel.z = 0.0;
            }
            p.vel_inv_mass[0] = vel.x;
            p.vel_inv_mass[1] = vel.y;
            p.vel_inv_mass[2] = vel.z;
        });
    }

    fn apply_nose_hoover_thermostat(&mut self, params: StepParams) {
        let [sum_ke, finite_count] =
            self.sum_finite(|p| 0.5 * speed_squared(p) / f64::from(p.vel_inv_mass[3]));

        if sum_ke.is_finite() && finite_count > 0.0 {
            let dof = params.dof_per_particle * (finite_count as f32).max(1.0);
            let q = (dof * params.target_kt.max(0.05)) * 10.0;
            let dxi = (2.0 * (sum_ke as f32) - dof * params.target_kt) / q.max(1.0);
            if dxi.is_finite() {
                let prev_xi = if self.nose_hoover_xi.is_finite() {
                    self.nose_hoover_xi
                } else {
                    0.0
                };
                let next_xi = (prev_xi + params.dt * dxi).clamp(-10.0, 10.0);
                if next_xi.is_finite() {
                    self.nose_hoover_xi = next_xi;
                }
            }
        }

        let scale = if self.nose_hoover_xi.is_finite() {
            (-self.nose_hoover_xi * params.dt).clamp(-0.5, 0.5).exp()
        } else {
            self.nose_hoover_xi = 0.0;
            1.0
        };

        if scale.is_finite() {
            let is_3d = params.is_3d;
            for_each_mut(&mut self.particles, VELOCITY_GRAIN, |p| {
                p.vel_inv_mass[0] *= scale;
                p.vel_inv_mass[1] *= scale;
                if is_3d {
                    p.vel_inv_mass[2] *= scale;
                }
            });
        }
    }

    fn clamp_velocities(&mut self, max_v: f32) {
        for_each_mut(&mut self.particles, VELOCITY_GRAIN, |p| {
            let v = Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
            let vc = clamp_vec3_finite(v, max_v);
            p.vel_inv_mass[0] = vc.x;
            p.vel_inv_mass[1] = vc.y;
            p.vel_inv_mass[2] = vc.z;
        });
    }
}

fn speed_squared(p: &ParticleGpu) -> f64 {
    let [vx, vy, vz] = [0, 1, 2].map(|axis| f64::from(p.vel_inv_mass[axis]));
    vx * vx + vy * vy + vz * vz
}
