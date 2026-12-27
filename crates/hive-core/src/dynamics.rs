//! Canonical velocity rescaling, degrees of freedom and the energy that a run exchanges with its
//! surroundings.
//!
//! The thermostat is the stochastic velocity rescaling of Bussi, Donadio and Parrinello, J. Chem.
//! Phys. 126, 014101 (2007), doi:10.1063/1.2408420. All velocities are multiplied by one factor
//! `α`. Equation (A7) of the paper gives its exact distribution over a finite time `Δt`:
//!
//! `α² = c + (1 − c)·K̄/(N_f·K)·(R₁² + S) + 2·R₁·√(c·(1 − c)·K̄/(N_f·K))`, `c = exp(−Δt/τ)`,
//!
//! with the kinetic energy `K`, its target `K̄ = N_f·kT/2`, a standard normal `R₁` and a sum `S`
//! of `N_f − 1` squared standard normals. The random numbers do not depend on `K`. They are
//! drawn on the CPU for both engines, which only insert their kinetic energy.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, StandardNormal};

use crate::config::{BoundaryMode, ForceKind, IntegratorMode, SimulationConfig, ThermostatMode};
use crate::fire::FireState;
use crate::gpu_types::SpeciesGpu;

/// Separates these random numbers from those of the initial state with the same seed.
const DRAW_SALT: u64 = 0x6373_7672 << 32;

/// Whether a total momentum of zero stays zero: no force, wall or random kick changes it, or its
/// changes are removed. A single particle starts with a momentum of its own.
pub fn conserves_momentum(config: &SimulationConfig) -> bool {
    let s = &config.simulation;
    let isolated = s.boundary == BoundaryMode::Periodic
        && s.integrator == IntegratorMode::VelocityVerlet
        && s.thermostat != ThermostatMode::Langevin
        && (s.count != 1 || s.remove_drift > 0)
        && fields_only_turn_momentum(config);
    // `tersoff_simple` pushes the two particles of a pair by different amounts, and a particle
    // that changes its mass at a given velocity changes its momentum.
    let opposite_forces = !config
        .pairwise
        .iter()
        .any(|rule| rule.kind == ForceKind::TersoffSimple);
    isolated && (s.remove_drift > 0 || (opposite_forces && !reactions_change_masses(config)))
}

/// Whether there are no external forces but a magnetic field that turns all particles alike. It
/// then turns their total momentum too and cannot create any.
pub(crate) fn fields_only_turn_momentum(config: &SimulationConfig) -> bool {
    if config.individual.is_empty() {
        return true;
    }
    // A field for one species counts like one for all if the model has no other. The field takes
    // neutral particles for particles of unit charge.
    let turn = |species: &SpeciesGpu| {
        let [_, mass, _, charge] = species.phys;
        let charge = if charge.abs() > 1e-6 { charge } else { 1.0 };
        Vec3::from_slice(&species.magnetic_vec) * (charge / mass)
    };
    let species = config.to_gpu_species();
    config
        .individual
        .iter()
        .all(|rule| rule.kind == ForceKind::MagneticField)
        && species.windows(2).all(|p| turn(&p[0]) == turn(&p[1]))
}

fn reactions_change_masses(config: &SimulationConfig) -> bool {
    let mass = |name: &str| {
        let index = config.species_index(name)?;
        Some(config.particles[index].def.mass)
    };
    let changes = |from: &str, to: &str| match (mass(from), mass(to)) {
        (Some(a), Some(b)) => a != b,
        // Such a rule is not applied.
        _ => false,
    };
    let converts = config.particles.iter().any(|species| {
        let target = species.def.convert_to.as_ref();
        target.is_some_and(|target| changes(&species.name, &target.target_type))
    });
    let reacts = config.reactions.iter().any(|rule| {
        let mut pairs = rule.reactants.iter().zip(&rule.products);
        pairs.any(|(from, to)| changes(from, to))
    });
    converts || reacts
}

/// Quadratic terms in the kinetic energy of `particles` particles. A conserved total momentum,
/// which is zero from the start, takes one away for every dimension.
pub fn degrees_of_freedom(config: &SimulationConfig, particles: usize) -> f64 {
    let d = if config.simulation.three_dimensions {
        3
    } else {
        2
    };
    let fixed = if conserves_momentum(config) { d } else { 0 };
    (d * particles).saturating_sub(fixed) as f64
}

/// Share of all quadratic terms in the kinetic energy that `velocityRescale` keeps at its target
/// temperature. The reported temperature counts all of them and reads lower by this factor.
pub fn thermostatted_share(config: &SimulationConfig, particles: usize) -> f64 {
    let s = &config.simulation;
    if s.integrator != IntegratorMode::VelocityVerlet
        || s.thermostat != ThermostatMode::VelocityRescale
    {
        return 1.0;
    }
    let dimensions = if s.three_dimensions { 3 } else { 2 };
    degrees_of_freedom(config, particles) / (dimensions * particles).max(1) as f64
}

/// Whether the engines book the energy that thermostat, drift removal and volume moves exchange
/// with the particles. The energy less the booked amount is then conserved up to the error of the
/// integrator, except by reactions, by forces that are not the gradient of an energy and by the
/// limits on speeds and forces.
pub fn books_energy(config: &SimulationConfig) -> bool {
    let s = &config.simulation;
    s.integrator == IntegratorMode::VelocityVerlet
        && match s.thermostat {
            ThermostatMode::VelocityRescale => true,
            ThermostatMode::None => s.remove_drift > 0,
            _ => false,
        }
        && config.reactions.is_empty()
        && config.particles.iter().all(|p| p.def.convert_to.is_none())
}

/// Whether the motion of the centre of mass is removed after `completed_step` steps.
pub fn removes_drift_at(config: &SimulationConfig, completed_step: u64) -> bool {
    let s = &config.simulation;
    s.remove_drift > 0
        && s.integrator == IntegratorMode::VelocityVerlet
        && completed_step.is_multiple_of(u64::from(s.remove_drift))
}

/// The random part of one velocity rescaling.
///
/// With `K` inserted, `δ = α² − 1 = gain/K − loss + cross/√K`. The terms of `δ` are of its own
/// size, so that no digits cancel, whereas `α²` in single precision would lose all but a few of
/// them for a time step that is short compared with `τ`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RescaleDraw {
    /// `1 − c`.
    pub loss: f64,
    /// `(1 − c)·(kT/2)·(R₁² + S)`.
    pub gain: f64,
    /// `2·R₁·√(c·(1 − c)·kT/2)`.
    pub cross: f64,
}

impl RescaleDraw {
    /// The rescaling after step number `step` of a run at the temperature `kt`.
    pub fn new(rng_seed: u32, step: u64, dof: f64, kt: f64, dt: f64, tau: f64) -> Self {
        if dof < 1.0 {
            return Self::default();
        }
        let mut rng = ChaCha8Rng::seed_from_u64(DRAW_SALT | u64::from(rng_seed));
        rng.set_stream(step);
        let normal: f64 = rng.sample(StandardNormal);
        let others = ChiSquared::new(dof - 1.0).map_or(0.0, |chi| rng.sample(chi));
        let loss = -(-dt / tau).exp_m1();
        let half_kt = 0.5 * kt.max(0.0);
        Self {
            loss,
            gain: loss * half_kt * (normal * normal + others),
            cross: 2.0 * normal * ((1.0 - loss) * loss * half_kt).sqrt(),
        }
    }

    /// `δ = α² − 1` for the kinetic energy `kinetic`, or zero for particles at rest: their
    /// velocities have no direction that could be scaled.
    pub fn delta(&self, kinetic: f64) -> f64 {
        if !(kinetic.is_finite() && kinetic > 0.0) {
            return 0.0;
        }
        let delta = self.gain / kinetic - self.loss + self.cross / kinetic.sqrt();
        // A square cannot be negative, but its rounded value can.
        delta.max(-1.0)
    }
}

/// `α − 1` for `δ = α² − 1`.
pub fn rescale_factor(delta: f64) -> f64 {
    delta / (1.0 + (1.0 + delta).sqrt())
}

/// A sum in two parts, as the GPU accumulates it. The CPU leaves `low` at zero.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SplitSum {
    pub high: f64,
    pub low: f64,
}

impl SplitSum {
    pub fn value(&self) -> f64 {
        self.high + self.low
    }

    pub fn add(&mut self, term: f64) {
        self.high += term;
    }
}

/// Energy that the particles have received since the start of the run.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct EnergyExchange {
    /// Heat from the velocity rescaling.
    pub thermostat: SplitSum,
    /// From removing the motion of the centre of mass. It is never positive.
    pub drift_removal: SplitSum,
    /// From accepted volume moves.
    pub volume_moves: f64,
}

impl EnergyExchange {
    pub fn total(&self) -> f64 {
        self.thermostat.value() + self.drift_removal.value() + self.volume_moves
    }
}

/// What the new kinds of dynamics remember from one step to the next.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct DynamicsState {
    pub exchange: EnergyExchange,
    pub fire: FireState,
}

#[cfg(test)]
mod tests;
