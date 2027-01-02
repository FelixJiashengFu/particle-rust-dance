//! Energy minimization with FIRE 2.0, see [`crate::fire`].
#![forbid(unsafe_code)]

use rayon::prelude::*;

use super::ensemble::velocity;
use super::f32_backend::F32Sim;
use crate::config::IntegratorMode;
use crate::fire::{FireMove, FireSettings, Minimization, Totals};
use crate::gpu_types::ParticleGpu;

/// Largest squared length of a vector per particle. A vector that is not finite counts as zero,
/// as in the integrator.
pub(super) fn largest(
    particles: &[ParticleGpu],
    vector: impl Fn(&ParticleGpu) -> [f64; 3] + Sync,
) -> f64 {
    particles
        .par_iter()
        .with_min_len(2048)
        .map(|p| square(vector(p)))
        .filter(|x| x.is_finite())
        .reduce(|| 0.0, f64::max)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn square(a: [f64; 3]) -> f64 {
    dot(a, a)
}

fn force(p: &ParticleGpu) -> [f64; 3] {
    [0, 1, 2].map(|k| f64::from(p.force_pot[k]))
}

/// A power of two that brings values up to `√largest_square` to about one.
pub(super) fn unit(largest_square: f64) -> f64 {
    if largest_square > 0.0 {
        2.0f64.powi(-(0.5 * largest_square.log2()).ceil() as i32)
    } else {
        1.0
    }
}

impl F32Sim {
    /// Sums for the next step of the search. The sums of a run with a neighbor list are integers
    /// of a fixed unit, in which small forces would vanish. Powers of two bring them to a common
    /// size first and do not round.
    fn search_totals(&self) -> Totals {
        let max_force_sq = largest(&self.particles, force);
        let to_force = unit(max_force_sq);
        let to_speed = unit(largest(&self.particles, velocity));
        let [power, force_sq, speed_sq] = self.particle_totals(|p| {
            let f = force(p).map(|x| x * to_force);
            let v = velocity(p).map(|x| x * to_speed);
            [dot(f, v), square(f), square(v)]
        });
        Totals {
            power: power / (to_force * to_speed),
            force_sq: force_sq / (to_force * to_force),
            speed_sq: speed_sq / (to_speed * to_speed),
            max_force_sq,
        }
    }

    /// Plans the next step of the search, or returns `None` once the configuration is final.
    pub(super) fn next_search_step(&mut self) -> Option<FireMove> {
        if self.dynamics.fire.at_rest() {
            return None;
        }
        let totals = self.search_totals();
        let settings = FireSettings::of(&self.effective_config);
        let step = self.dynamics.fire.advance(&totals, &settings);
        if self.dynamics.fire.at_rest() {
            self.stop_all_particles();
            return None;
        }
        Some(step)
    }

    /// Velocities of the search have no meaning outside of it.
    pub(super) fn stop_all_particles(&mut self) {
        for p in &mut self.particles {
            p.vel_inv_mass[..3].fill(0.0);
        }
    }

    /// How far `integrator: fire` has come. `None` for other integrators.
    pub(super) fn f32_minimization(&self) -> Option<Minimization> {
        let s = &self.effective_config.simulation;
        (s.integrator == IntegratorMode::Fire).then(|| {
            let max_force = largest(&self.particles, force).sqrt();
            Minimization::new(&self.dynamics.fire, max_force, s.force_tolerance)
        })
    }
}
