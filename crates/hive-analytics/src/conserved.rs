//! Drift of the energy that a thermostatted run should conserve.

use hive_core::dynamics::degrees_of_freedom;
use hive_core::SimulationConfig;
use serde::Serialize;

use crate::thermo::ThermoHistory;

/// How the effective energy `K + U − (exchanged energy)` of a run has changed. It would be
/// constant without the error of the time step, whatever the thermostat does (Bussi, Donadio and
/// Parrinello, J. Chem. Phys. 126, 014101 (2007)).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ConservedEnergy {
    pub initial: f64,
    pub latest: f64,
    /// Energy that thermostat, drift removal and volume moves have given to the particles.
    pub exchanged: f64,
    /// Largest change from the first sample, per particle, and the step of that sample.
    pub largest_change_per_particle: f64,
    pub largest_change_step: u64,
    /// The kinetic energy of the thermostat target is `degrees_of_freedom·kT/2`.
    pub degrees_of_freedom: f64,
}

impl ConservedEnergy {
    /// `None` unless the samples carry the conserved energy.
    pub fn of(
        history: &ThermoHistory,
        config: &SimulationConfig,
        particles: usize,
    ) -> Option<Self> {
        let mut samples = history
            .points()
            .iter()
            .filter_map(|point| Some((point, point.conserved_energy?)));
        let (first, initial) = samples.next()?;
        let (mut last, mut latest) = (first, initial);
        let (mut largest, mut largest_step) = (0.0, first.step);
        for (point, energy) in samples {
            let change = (energy - initial).abs();
            if change > largest {
                (largest, largest_step) = (change, point.step);
            }
            (last, latest) = (point, energy);
        }
        let energy = f64::from(last.kinetic_energy) + f64::from(last.potential_energy);
        Some(Self {
            initial,
            latest,
            exchanged: energy - latest,
            largest_change_per_particle: largest / particles.max(1) as f64,
            largest_change_step: largest_step,
            degrees_of_freedom: degrees_of_freedom(config, particles),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermo::ThermoPoint;

    #[test]
    fn the_largest_change_and_the_exchange_come_from_the_samples() {
        let mut history = ThermoHistory::new(8);
        let config = SimulationConfig::default();
        assert_eq!(ConservedEnergy::of(&history, &config, 4), None);
        for (step, kinetic, exchanged) in [(0, 2.0, 0.0), (5, 6.0, 3.0), (10, 9.0, 6.5)] {
            let point = ThermoPoint {
                step,
                time: step as f64,
                kinetic_energy: kinetic,
                potential_energy: -1.0,
                ..Default::default()
            };
            history.push(point.with_exchange(Some(exchanged)));
        }
        let found = ConservedEnergy::of(&history, &config, 4).expect("samples");
        assert_eq!(
            (found.initial, found.latest, found.exchanged),
            (1.0, 1.5, 6.5)
        );
        assert_eq!(found.largest_change_per_particle, 0.25);
        assert_eq!(found.largest_change_step, 5);
        // Written and read as every other number of a run.
        let text = serde_json::to_string(&history).expect("json");
        assert_eq!(
            serde_json::from_str::<ThermoHistory>(&text).expect("json"),
            history
        );
    }
}
