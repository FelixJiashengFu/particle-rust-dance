//! Energy minimization with FIRE 2.0.
//!
//! The particles move like masses that are pushed downhill. Their velocities are turned toward
//! the forces while the motion does work, and are set to zero when it goes uphill. The time step
//! grows on a steady descent. The rules and the default parameters are those of Guénolé et al.,
//! Comput. Mater. Sci. 175, 109584 (2020), doi:10.1016/j.commatsci.2020.109584 (Algorithm 2 with
//! the semi-implicit Euler step of Algorithm 4, Table 1). This is an independent implementation.
//!
//! All particles have the mass one here, because real masses slow the search down without changing
//! the minima. One step needs four totals of the present configuration, see [`Totals`]. The speed
//! after the push follows from them, so that a second pass over the particles is not needed.
//! `fire.wgsl` repeats [`FireState::advance`] on the GPU.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::config::{IntegratorMode, SimulationConfig};
use crate::state::ParticleSnapshot;

/// Steps downhill before the time step grows (`delaystep`).
pub const DELAY: u32 = 20;
/// `dtgrow` and `dtshrink`.
pub const GROW: f32 = 1.1;
pub const SHRINK: f32 = 0.5;
/// Mixing of velocity and force, and its reduction (`alpha0`, `alphashrink`).
pub const ALPHA_START: f32 = 0.25;
pub const ALPHA_SHRINK: f32 = 0.99;
/// Longest and shortest time step in units of the first one (`tmax`, `tmin`).
pub const LONGEST: f32 = 10.0;
pub const SHORTEST: f32 = 0.02;
/// Consecutive steps without progress after which the search gives up (`vdfmax`).
pub const MAX_UPHILL: u32 = 2000;

const SEARCHING: u32 = 1;
const CONVERGED: u32 = 2;
const STUCK: u32 = 3;

/// The adaptive part of the search, shared with `fire.wgsl`. All zeros stand for a new search.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct FireState {
    pub dt: f32,
    pub alpha: f32,
    /// Largest force on a particle when the search last looked.
    pub max_force: f32,
    /// Configurations whose forces the search has used.
    pub evaluations: u32,
    pub downhill: u32,
    pub uphill: u32,
    /// 1 while searching, 2 when converged, 3 when stuck.
    pub status: u32,
    pub unused: u32,
}

/// Settings of the search that stay the same from step to step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FireSettings {
    pub dt: f32,
    /// Largest displacement of a particle in one step, the same as for `integrator: minimize`.
    pub max_step: f32,
    pub tolerance: f32,
}

impl FireSettings {
    pub fn of(config: &SimulationConfig) -> Self {
        let s = &config.simulation;
        Self {
            dt: s.dt,
            max_step: (s.max_velocity.max(1e-3) * s.dt).min(s.min_grid_size * 0.25),
            tolerance: s.force_tolerance.unwrap_or(0.0),
        }
    }
}

/// Sums over all particles with positions, velocities `v` and forces `F` of one time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Totals {
    /// `Σ F·v`.
    pub power: f64,
    /// `Σ F²`.
    pub force_sq: f64,
    /// `Σ v²`.
    pub speed_sq: f64,
    /// Largest `F²` of a particle.
    pub max_force_sq: f64,
}

/// How every particle moves: `v ← keep·v + push·F` and `x ← x − back·v_old + dt·v`. Zeros leave
/// all particles where they are, at rest.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FireMove {
    pub keep: f32,
    pub push: f32,
    pub dt: f32,
    pub back: f32,
    pub max_step: f32,
}

impl FireState {
    pub fn converged(&self) -> bool {
        self.status == CONVERGED
    }

    /// Whether the search gave up because it could not find a way downhill.
    pub fn stuck(&self) -> bool {
        self.status == STUCK
    }

    /// Whether the configuration no longer changes.
    pub fn at_rest(&self) -> bool {
        self.converged() || self.stuck()
    }

    /// Decides about the next step.
    pub fn advance(&mut self, totals: &Totals, settings: &FireSettings) -> FireMove {
        if self.at_rest() {
            return FireMove::default();
        }
        let first = self.status != SEARCHING;
        if first {
            // The velocities may stem from a simulation and count as zero.
            *self = Self {
                dt: settings.dt,
                alpha: ALPHA_START,
                status: SEARCHING,
                ..Self::default()
            };
        }
        self.evaluations = self.evaluations.saturating_add(1);
        self.max_force = totals.max_force_sq.sqrt() as f32;
        if self.max_force <= settings.tolerance {
            self.status = CONVERGED;
            return FireMove::default();
        }
        let descends = !first && totals.power > 0.0;
        if descends {
            self.downhill = self.downhill.saturating_add(1);
            self.uphill = 0;
            if self.downhill > DELAY {
                self.dt = (self.dt * GROW).min(LONGEST * settings.dt);
                self.alpha *= ALPHA_SHRINK;
            }
        } else {
            self.downhill = 0;
            self.uphill += 1;
            if self.uphill > MAX_UPHILL {
                self.status = STUCK;
                return FireMove::default();
            }
            if self.evaluations >= DELAY {
                if self.dt * SHRINK >= SHORTEST * settings.dt {
                    self.dt *= SHRINK;
                }
                self.alpha = ALPHA_START;
            }
        }
        self.next_move(descends, first, totals, settings.max_step)
    }

    fn next_move(&self, descends: bool, first: bool, totals: &Totals, max_step: f32) -> FireMove {
        let (dt, alpha) = (f64::from(self.dt), f64::from(self.alpha));
        // Length of `v + dt·F` over that of `F`.
        let ratio = if descends {
            let square = totals.speed_sq / totals.force_sq
                + 2.0 * dt * totals.power / totals.force_sq
                + dt * dt;
            square.sqrt()
        } else {
            dt
        };
        FireMove {
            keep: if descends { 1.0 - self.alpha } else { 0.0 },
            push: ((1.0 - alpha) * dt + alpha * ratio) as f32,
            dt: self.dt,
            back: if descends || first {
                0.0
            } else {
                0.5 * self.dt
            },
            max_step,
        }
    }
}

/// How a minimization ended.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Minimization {
    pub converged: bool,
    /// Whether the search gave up before.
    pub stuck: bool,
    /// Largest force on a particle of the final configuration.
    pub max_force: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_tolerance: Option<f32>,
    /// Force evaluations up to the final configuration, including that of the start.
    pub force_evaluations: u64,
}

impl Minimization {
    /// Describes `frame`, the last configuration of the search `state`.
    pub fn of_frame(state: &FireState, frame: &ParticleSnapshot, tolerance: Option<f32>) -> Self {
        let square = |f: &[f32; 3]| f.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let largest = frame.forces.iter().map(square).fold(0.0, f64::max);
        Self::new(state, largest.sqrt(), tolerance)
    }

    /// Describes the configuration with the largest force `max_force`, which `state` has reached
    /// but perhaps not looked at.
    pub fn new(state: &FireState, max_force: f64, tolerance: Option<f32>) -> Self {
        let limit = f64::from(tolerance.unwrap_or(0.0));
        let pending = u64::from(!state.at_rest());
        Self {
            // The search compares in single precision, which can differ in the last digit.
            converged: state.converged() || max_force <= limit,
            stuck: state.stuck(),
            max_force,
            force_tolerance: tolerance,
            force_evaluations: u64::from(state.evaluations) + pending,
        }
    }
}

/// Whether a search in the energy landscape of `old` has to start over in that of `new`.
pub fn restarts(old: &SimulationConfig, new: &SimulationConfig) -> bool {
    let searches = |c: &SimulationConfig| c.simulation.integrator == IntegratorMode::Fire;
    searches(old) != searches(new)
        || FireSettings::of(old) != FireSettings::of(new)
        || old.force_parameters_differ(new)
}

#[cfg(test)]
mod tests;
