//! Checks for `thermostat: velocityRescale`, `removeDrift` and `integrator: fire`.

use super::{ValidationLevel, ValidationMessage};
use crate::barostat::interaction_range;
use crate::config::{BoundaryMode, ForceKind, IntegratorMode, SimulationConfig, ThermostatMode};
use crate::dynamics::fields_only_turn_momentum;
use crate::potentials::PairCutoff;

pub(super) fn validate(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let mut emit = |level, message: &str| {
        msgs.push(ValidationMessage {
            level,
            message: message.to_string(),
        });
    };
    check_rescaling(cfg, &mut emit);
    check_drift_removal(cfg, &mut emit);
    check_minimization(cfg, &mut emit);
}

fn check_rescaling(cfg: &SimulationConfig, emit: &mut impl FnMut(ValidationLevel, &str)) {
    use ValidationLevel::{Error, Warning};
    let s = &cfg.simulation;
    if !(s.thermostat_tau.is_finite() && s.thermostat_tau > 0.0) {
        emit(
            Error,
            "`simulation.thermostatTau` must be a finite time above zero.",
        );
    }
    let active = s.integrator == IntegratorMode::VelocityVerlet
        && s.thermostat == ThermostatMode::VelocityRescale;
    if !active {
        return;
    }
    if s.thermostat_tau < s.dt {
        emit(
            Warning,
            "`thermostatTau` is shorter than the time step. The kinetic energy is then drawn almost anew in every step, which slows the motion of the particles down.",
        );
    }
    if s.target_velocity <= 0.0 && !cfg.annealing.iter().any(|stage| stage.enabled) {
        emit(
            Warning,
            "`thermostat: velocityRescale` has the target temperature zero and brings all particles to rest. Set `targetVelocity` = d*T.",
        );
    }
}

fn check_drift_removal(cfg: &SimulationConfig, emit: &mut impl FnMut(ValidationLevel, &str)) {
    let s = &cfg.simulation;
    if s.remove_drift == 0 {
        return;
    }
    if s.integrator != IntegratorMode::VelocityVerlet || s.thermostat == ThermostatMode::Langevin {
        emit(
            ValidationLevel::Error,
            "`simulation.removeDrift` needs `integrator: velocityVerlet` without the Langevin thermostat. Random kicks move the centre of mass on purpose, and it carries thermal energy.",
        );
    }
    if s.boundary != BoundaryMode::Periodic || !fields_only_turn_momentum(cfg) {
        emit(
            ValidationLevel::Error,
            "`simulation.removeDrift` needs a periodic box without external forces. Walls and fields change the total momentum as part of the motion. Only a `magneticField` that turns all particles alike is allowed.",
        );
    }
}

fn check_minimization(cfg: &SimulationConfig, emit: &mut impl FnMut(ValidationLevel, &str)) {
    use ValidationLevel::{Error, Warning};
    let s = &cfg.simulation;
    if s.force_tolerance
        .is_some_and(|limit| !(limit.is_finite() && limit > 0.0))
    {
        emit(
            Error,
            "`simulation.forceTolerance` must be a finite force above zero.",
        );
    }
    if s.integrator != IntegratorMode::Fire {
        if s.force_tolerance.is_some() {
            emit(
                Warning,
                "`simulation.forceTolerance` has an effect only with `integrator: fire`.",
            );
        }
        return;
    }
    let converts = cfg.particles.iter().any(|p| p.def.convert_to.is_some());
    if !cfg.reactions.is_empty() || converts {
        emit(
            Error,
            "`integrator: fire` needs particles that keep their species. Remove `reactions` and `convertTo`.",
        );
    }
    if !s.barostat.is_none() {
        emit(
            Error,
            "`integrator: fire` searches at a fixed volume. Remove `simulation.barostat`.",
        );
    }
    let has = |kind| cfg.individual.iter().any(|rule| rule.kind == kind);
    if has(ForceKind::MagneticField) && !s.magnetic_rotation {
        emit(
            Error,
            "`integrator: fire` cannot be combined with `magneticField`, a force that depends on the velocity and does no work.",
        );
    }
    let tersoff = |rule: &crate::config::PairwiseForceRule| rule.kind == ForceKind::TersoffSimple;
    if has(ForceKind::Vortex) || cfg.pairwise.iter().any(tersoff) {
        emit(
            Warning,
            "`vortex` and `tersoff_simple` forces are not the gradient of an energy. `integrator: fire` may not find an end.",
        );
    }
    // A failure to build the table is reported by the rule checks.
    let unbounded = cfg
        .try_to_gpu_pair_table()
        .is_ok_and(|table| interaction_range(&table) == PairCutoff::Unbounded);
    let steps = |rule: &crate::config::PairwiseForceRule| {
        rule.kind == ForceKind::Harmonic && !rule.has_switch()
    };
    if unbounded || cfg.pairwise.iter().any(steps) {
        emit(
            Warning,
            "Some pair forces jump where the cell grid or a `harmonic` cutoff ends them. `integrator: fire` can hang there above its `forceTolerance`. Use `switchOn` and `switchOff`, or `shiftedForceCutoff` for Lennard-Jones.",
        );
    }
}
