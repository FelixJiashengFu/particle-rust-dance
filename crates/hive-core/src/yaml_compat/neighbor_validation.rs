use super::{ValidationLevel, ValidationMessage};
use crate::barostat::interaction_range;
use crate::neighbor_range::NeighborRange;
use crate::potentials::PairCutoff;
use crate::SimulationConfig;

/// Checks what a neighbor list that is kept over several steps relies on.
pub(super) fn validate(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let s = &cfg.simulation;
    let mut emit = |level, message: String| msgs.push(ValidationMessage { level, message });
    // Squaring a negative cutoff in the distance test would give it a positive range.
    for (index, reaction) in cfg.reactions.iter().enumerate() {
        if reaction.cutoff < 0.0 {
            emit(
                ValidationLevel::Error,
                format!("`reactions[{index}].cutoff` must be nonnegative."),
            );
        }
    }
    if !s.neighbor_skin.is_finite() || s.neighbor_skin < 0.0 {
        emit(
            ValidationLevel::Error,
            format!(
                "`simulation.neighborSkin` must be zero or a positive length, got {}.",
                s.neighbor_skin
            ),
        );
        return;
    }
    if !s.uses_neighbor_list() {
        return;
    }
    if cfg.has_stillinger_weber() || cfg.requires_local_count() {
        emit(
            ValidationLevel::Error,
            "`simulation.neighborSkin` supports radial pairs and `suttonChen` only. Remove it for Stillinger-Weber and Tersoff potentials.".into(),
        );
        return;
    }
    // A failure to build the table is reported by the rule checks.
    let Ok(table) = cfg.try_to_gpu_pair_table() else {
        return;
    };
    match interaction_range(&table) {
        PairCutoff::Unbounded => emit(
            ValidationLevel::Error,
            "`simulation.neighborSkin` needs a finite cutoff on every interaction. Use `switchOn` and `switchOff` on radial pairs, `shiftedForceCutoff` for Lennard-Jones or `cutoff` for Yukawa and harmonic pairs.".into(),
        ),
        PairCutoff::Finite(range) if range > s.min_grid_size => emit(
            ValidationLevel::Error,
            format!(
                "`simulation.neighborSkin` needs `minGridSize` of at least the longest interaction range ({range}), got {}.",
                s.min_grid_size
            ),
        ),
        PairCutoff::Finite(range) if s.neighbor_skin > range => emit(
            ValidationLevel::Warning,
            format!(
                "`simulation.neighborSkin` ({}) is longer than the interaction range ({range}). Most listed pairs will not interact. Start with a tenth to a fifth of the range.",
                s.neighbor_skin
            ),
        ),
        PairCutoff::Finite(_) | PairCutoff::Empty => {}
    }
    if let Ok(Some(range)) = NeighborRange::for_config(cfg, &table) {
        if range.force_cap < s.max_force {
            emit(
                ValidationLevel::Info,
                format!(
                    "With `simulation.neighborSkin` the force of one potential between two particles is capped at {:.3e}, below `maxForce` ({:.3e}). Only overlapping particles reach this.",
                    range.force_cap, s.max_force
                ),
            );
        }
    }
}
