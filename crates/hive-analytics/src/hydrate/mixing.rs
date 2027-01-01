//! Mixing-history hydration for Extended XYZ trajectories.

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::Result;
use hive_core::{ParticleSnapshot, SimulationConfig};

use super::{OrderHydrationPolicy, TrajectoryHydrationOptions};
use crate::mixing::{mixing_snapshot, MixingFrame};
use crate::pipeline::{AnalyticsParams, DEFAULT_MAX_HEAVY_PARTICLES};

/// Controls how `mixing_history` is populated when hydrating an Extended XYZ trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixingHydrationPolicy {
    /// Skip populating `mixing_history` altogether (leaving it empty).
    Skip,
    /// Hydrate at most the latest `usize` eligible frames into `mixing_history`.
    Latest(usize),
    /// Hydrate all eligible frames into `mixing_history`.
    #[default]
    All,
}

fn effective_capacity(policy: MixingHydrationPolicy, capacity: Option<usize>) -> Option<usize> {
    match (policy, capacity) {
        (MixingHydrationPolicy::Skip, _) => Some(0),
        (MixingHydrationPolicy::Latest(p), Some(c)) => Some(p.min(c)),
        (MixingHydrationPolicy::Latest(p), None) => Some(p),
        (MixingHydrationPolicy::All, cap) => cap,
    }
}

pub(super) fn hydrate_mixing_history(
    frames: &[Arc<ParticleSnapshot>],
    config: &SimulationConfig,
    options: &TrajectoryHydrationOptions<'_>,
) -> (Vec<MixingFrame>, Option<f32>) {
    hydrate_mixing_history_with(frames, config, options, mixing_snapshot)
}

pub(super) fn hydrate_mixing_history_with<F>(
    frames: &[Arc<ParticleSnapshot>],
    config: &SimulationConfig,
    options: &TrajectoryHydrationOptions<'_>,
    mut eval: F,
) -> (Vec<MixingFrame>, Option<f32>)
where
    F: FnMut(&ParticleSnapshot, f32) -> Result<MixingFrame>,
{
    let effective_cap = effective_capacity(options.mixing_policy, options.mixing_history_capacity);
    if effective_cap == Some(0) {
        return (Vec::new(), None);
    }
    if config.species_count() < 2 {
        return (Vec::new(), None);
    }
    let cutoff = options.mixing_cutoff.or_else(|| {
        AnalyticsParams::for_config(config)
            .materials
            .map(|m| m.cutoff)
    });
    let Some(cutoff) = cutoff.filter(|c| c.is_finite() && *c > 0.0) else {
        return (Vec::new(), None);
    };
    let max_heavy = match options.order_policy {
        OrderHydrationPolicy::EmbeddedOrRecompute {
            max_heavy_particles,
        } => max_heavy_particles,
        OrderHydrationPolicy::EmbeddedOnly | OrderHydrationPolicy::Skip => {
            DEFAULT_MAX_HEAVY_PARTICLES
        }
    };

    let eligible = |frame: &ParticleSnapshot| {
        frame.len() <= max_heavy && frame.species_names.len() >= 2 && frame.sim_time.is_finite()
    };
    let cap = effective_cap.unwrap_or(usize::MAX);
    let start = if cap < frames.len() {
        tail_start(frames, cap, eligible)
    } else {
        0
    };
    let (prefix, tail) = frames.split_at(start);
    let mut history = VecDeque::<MixingFrame>::new();
    for frame in tail {
        if !eligible(frame)
            || history
                .back()
                .is_some_and(|prev| frame.sim_time <= prev.time + 1e-12)
        {
            continue;
        }
        if let Ok(mix) = eval(frame, cutoff) {
            if history.len() == cap {
                history.pop_front();
            }
            history.push_back(mix);
        }
    }
    // A nonempty prefix is only possible for strictly increasing times. Fill
    // holes from failed evaluations without computing the rest of the history.
    for frame in prefix.iter().rev() {
        if history.len() == cap {
            break;
        }
        if eligible(frame) {
            if let Ok(mix) = eval(frame, cutoff) {
                history.push_front(mix);
            }
        }
    }
    (history.into(), Some(cutoff))
}

/// A malformed frame must not claim a timestamp. When times overlap or run
/// backwards, determine eligibility in order using only successful evaluations.
fn tail_start(
    frames: &[Arc<ParticleSnapshot>],
    cap: usize,
    eligible: impl Fn(&ParticleSnapshot) -> bool,
) -> usize {
    let mut next_time = f64::INFINITY;
    let mut remaining = cap;
    let mut start = 0;
    for (i, frame) in frames.iter().enumerate().rev() {
        if !eligible(frame) {
            continue;
        }
        if frame.sim_time + 1e-12 >= next_time {
            return 0;
        }
        next_time = frame.sim_time;
        if remaining == 1 {
            start = i;
        }
        remaining = remaining.saturating_sub(1);
    }
    start
}
