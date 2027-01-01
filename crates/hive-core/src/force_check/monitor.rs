//! Streaming observations between expensive derivative checks. A high count
//! means a frame was near a cap. Intermediate kicks are not observable here.
use super::{cap_counts, model::validate_particles};
use crate::{ParticleSnapshot, PrecisionTotals, SimulationConfig};
use anyhow::{ensure, Result};
use glam::DVec3;
use serde::Serialize;

/// Totals from native doubles when available, otherwise from the portable snapshot.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Totals {
    pub step: u64,
    pub energy: f64,
    pub momentum: [f64; 3],
    pub near_force_cap: usize,
    pub near_velocity_cap: usize,
    /// `energy` less what the particles have received since the start, see
    /// [`crate::dynamics::books_energy`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conserved_energy: Option<f64>,
}

impl Totals {
    fn read(
        cfg: &SimulationConfig,
        frame: &ParticleSnapshot,
        exchanged: Option<f64>,
        precise: Option<PrecisionTotals>,
    ) -> Result<Self> {
        validate_particles(frame, cfg.particles.len())?;
        let (near_force_cap, near_velocity_cap) = cap_counts(cfg, frame, precise.is_some());
        let (energy, momentum) = if let Some(native) = precise {
            (native.total_energy, DVec3::from(native.momentum))
        } else {
            let mut momentum = DVec3::ZERO;
            let mut kinetic = 0.0;
            let mut potential = 0.0;
            for (i, &kind) in frame.types.iter().enumerate() {
                let mass = f64::from(cfg.particles[kind as usize].def.mass.max(1e-4));
                let velocity = DVec3::from_array(frame.velocities[i].map(f64::from));
                momentum += mass * velocity;
                kinetic += 0.5 * mass * velocity.length_squared();
                potential += f64::from(frame.potential_energies[i]);
            }
            (kinetic + potential, momentum)
        };
        ensure!(
            energy.is_finite() && momentum.is_finite(),
            "non-finite trajectory totals"
        );
        Ok(Self {
            step: frame.step,
            energy,
            momentum: momentum.to_array(),
            near_force_cap,
            near_velocity_cap,
            conserved_energy: exchanged.map(|exchanged| energy - exchanged),
        })
    }
}

/// Peak changes are relative to the initial observed frame and normalized
/// by the particle count. They need physical interpretation for driven runs.
#[derive(Debug, Serialize)]
pub struct TrajectoryMonitor {
    pub count: usize,
    pub samples: u64,
    pub initial: Totals,
    pub last: Totals,
    pub max_energy_change_per_particle: f64,
    pub max_energy_change_step: u64,
    pub max_momentum_change_per_particle: f64,
    pub max_momentum_change_step: u64,
    pub near_cap_frames: u64,
    pub first_near_cap_step: Option<u64>,
    pub peak_near_force_cap: usize,
    pub peak_near_velocity_cap: usize,
    /// Largest change of the conserved energy, for runs that have one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_conserved_change_per_particle: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_conserved_change_step: Option<u64>,
}

impl TrajectoryMonitor {
    /// Starts from `frame`. `exchanged` is the energy that the particles have received from a
    /// thermostat or other sources by then, if the engine books it.
    pub fn new(
        cfg: &SimulationConfig,
        frame: &ParticleSnapshot,
        exchanged: Option<f64>,
    ) -> Result<Self> {
        Self::with_totals(cfg, frame, exchanged, None)
    }

    pub fn with_totals(
        cfg: &SimulationConfig,
        frame: &ParticleSnapshot,
        exchanged: Option<f64>,
        precise: Option<PrecisionTotals>,
    ) -> Result<Self> {
        let initial = Totals::read(cfg, frame, exchanged, precise)?;
        let mut monitor = Self {
            count: frame.len(),
            samples: 0,
            initial,
            last: initial,
            max_energy_change_per_particle: 0.0,
            max_energy_change_step: frame.step,
            max_momentum_change_per_particle: 0.0,
            max_momentum_change_step: frame.step,
            near_cap_frames: 0,
            first_near_cap_step: None,
            peak_near_force_cap: 0,
            peak_near_velocity_cap: 0,
            max_conserved_change_per_particle: None,
            max_conserved_change_step: None,
        };
        monitor.record(initial);
        Ok(monitor)
    }

    pub fn observe(
        &mut self,
        cfg: &SimulationConfig,
        frame: &ParticleSnapshot,
        exchanged: Option<f64>,
    ) -> Result<()> {
        self.observe_totals(cfg, frame, exchanged, None)
    }

    pub fn observe_totals(
        &mut self,
        cfg: &SimulationConfig,
        frame: &ParticleSnapshot,
        exchanged: Option<f64>,
        precise: Option<PrecisionTotals>,
    ) -> Result<()> {
        ensure!(
            frame.len() == self.count,
            "particle count changed during monitoring"
        );
        ensure!(frame.step > self.last.step, "monitored steps must increase");
        self.record(Totals::read(cfg, frame, exchanged, precise)?);
        Ok(())
    }

    /// Largest change of the energy that should stay constant, and its step. That is the total
    /// energy unless a thermostat books what it adds.
    pub fn largest_energy_error(&self) -> (f64, u64) {
        self.max_conserved_change_per_particle
            .zip(self.max_conserved_change_step)
            .unwrap_or((
                self.max_energy_change_per_particle,
                self.max_energy_change_step,
            ))
    }

    fn record(&mut self, t: Totals) {
        self.last = t;
        self.samples += 1;
        let change = (t.energy - self.initial.energy).abs() / self.count as f64;
        if change > self.max_energy_change_per_particle {
            self.max_energy_change_per_particle = change;
            self.max_energy_change_step = t.step;
        }
        if let (Some(now), Some(start)) = (t.conserved_energy, self.initial.conserved_energy) {
            let change = (now - start).abs() / self.count as f64;
            if self
                .max_conserved_change_per_particle
                .is_none_or(|largest| change > largest)
            {
                self.max_conserved_change_per_particle = Some(change);
                self.max_conserved_change_step = Some(t.step);
            }
        }
        let impulse = DVec3::from_array(t.momentum)
            .distance(DVec3::from_array(self.initial.momentum))
            / self.count as f64;
        if impulse > self.max_momentum_change_per_particle {
            self.max_momentum_change_per_particle = impulse;
            self.max_momentum_change_step = t.step;
        }
        if t.near_force_cap > 0 || t.near_velocity_cap > 0 {
            self.near_cap_frames += 1;
            self.first_near_cap_step.get_or_insert(t.step);
            self.peak_near_force_cap = self.peak_near_force_cap.max(t.near_force_cap);
            self.peak_near_velocity_cap = self.peak_near_velocity_cap.max(t.near_velocity_cap);
        }
    }
}
