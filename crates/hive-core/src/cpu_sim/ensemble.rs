//! Canonical velocity rescaling and removal of the motion of the centre of mass, with the energy
//! that both exchange with the particles.
#![forbid(unsafe_code)]

use super::minimize::{largest, unit};
use super::ordered_sum::ordered_sum;
use super::parallel::for_each_mut;
use super::{exact, CpuSimulation};
use crate::dynamics::{
    books_energy, degrees_of_freedom, removes_drift_at, rescale_factor, EnergyExchange, RescaleDraw,
};
use crate::gpu_types::ParticleGpu;
use crate::potentials::derive_rng_seed;

const GRAIN: usize = 2048;

pub(super) fn velocity(p: &ParticleGpu) -> [f64; 3] {
    [0, 1, 2].map(|axis| f64::from(p.vel_inv_mass[axis]))
}

impl CpuSimulation {
    /// Adds up `terms` over the particles. With a neighbor list the result does not depend on
    /// their storage order, and never on the number of threads. Terms that are not finite are
    /// left out.
    pub(super) fn particle_totals<const K: usize>(
        &self,
        terms: impl Fn(&ParticleGpu) -> [f64; K] + Sync,
    ) -> [f64; K] {
        if self.neighbors.is_some() {
            return exact::total(&self.particles, terms);
        }
        ordered_sum(0..self.particles.len(), &|| (), &|(), i| {
            terms(&self.particles[i]).map(|x| if x.is_finite() { x } else { 0.0 })
        })
    }

    /// The kinetic energy of all particles. The sums of a run with a neighbor list are integers of
    /// a fixed unit, in which particles that have just started from rest would have next to no
    /// energy. A power of two brings their speeds to about one first and does not round.
    fn kinetic_total(&self) -> f64 {
        let to_speed = unit(largest(&self.particles, velocity));
        let [kinetic] = self.particle_totals(|p| {
            let [x, y, z] = velocity(p).map(|x| x * to_speed);
            [0.5 * (x * x + y * y + z * z) / f64::from(p.vel_inv_mass[3])]
        });
        kinetic / (to_speed * to_speed)
    }

    /// One step of the stochastic velocity rescaling, see [`crate::dynamics`].
    pub(super) fn apply_velocity_rescaling(&mut self, dt: f32, target_kt: f32) {
        let config = &self.effective_config;
        let draw = RescaleDraw::new(
            derive_rng_seed(self.seed),
            self.step,
            degrees_of_freedom(config, self.particles.len()),
            f64::from(target_kt),
            f64::from(dt),
            f64::from(config.simulation.thermostat_tau),
        );
        let kinetic = self.kinetic_total();
        let delta = draw.delta(kinetic);
        if delta == 0.0 {
            return;
        }
        // Adding the small change keeps digits that a factor close to one would lose.
        let change = rescale_factor(delta) as f32;
        for_each_mut(&mut self.particles, GRAIN, |p| {
            for v in &mut p.vel_inv_mass[..3] {
                *v += *v * change;
            }
        });
        if books_energy(&self.effective_config) {
            self.dynamics.exchange.thermostat.add(delta * kinetic);
        }
    }

    /// Stops the motion of the centre of mass if that is due after the present step.
    pub(super) fn remove_drift_if_due(&mut self) {
        if !removes_drift_at(&self.effective_config, self.step.saturating_add(1)) {
            return;
        }
        let [mass, px, py, pz] = self.particle_totals(|p| {
            let mass = 1.0 / f64::from(p.vel_inv_mass[3]);
            let [x, y, z] = velocity(p);
            [mass, mass * x, mass * y, mass * z]
        });
        if mass <= 0.0 {
            return;
        }
        let momentum = [px, py, pz];
        let drift = momentum.map(|p| (p / mass) as f32);
        for_each_mut(&mut self.particles, GRAIN, |p| {
            for (v, u) in p.vel_inv_mass.iter_mut().zip(drift) {
                *v -= u;
            }
        });
        if books_energy(&self.effective_config) {
            let gained: f64 = drift
                .iter()
                .zip(momentum)
                .map(|(&u, p)| f64::from(u) * (0.5 * mass * f64::from(u) - p))
                .sum();
            self.dynamics.exchange.drift_removal.add(gained);
        }
    }

    /// Energy that thermostat, drift removal and volume moves have given to the particles since
    /// the start of the run. `None` if the configured dynamics do not book all of it.
    pub fn energy_exchange(&self) -> Option<EnergyExchange> {
        books_energy(&self.effective_config).then_some(self.dynamics.exchange)
    }

    /// The effective energy `H̃ = K + U − (exchanged energy)`. It would be constant without the
    /// error of the integrator.
    pub fn conserved_energy(&self) -> Option<f64> {
        let exchanged = self.energy_exchange()?.total();
        if let Some(totals) = self.precision_totals() {
            return Some(totals.total_energy - exchanged);
        }
        let [energy] = self.particle_totals(|p| {
            let [x, y, z] = velocity(p);
            let kinetic = 0.5 * (x * x + y * y + z * z) / f64::from(p.vel_inv_mass[3]);
            [kinetic + f64::from(p.force_pot[3])]
        });
        Some(energy - exchanged)
    }
}
