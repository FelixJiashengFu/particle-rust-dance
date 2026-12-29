//! Mixing-history hydration for Extended XYZ trajectories.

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

    if let Some(cap) = effective_cap {
        let mut eligible: Vec<&ParticleSnapshot> = Vec::new();
        let mut prev_time: Option<f64> = None;
        for frame in frames {
            if frame.len() > max_heavy
                || frame.species_names.len() < 2
                || !frame.sim_time.is_finite()
            {
                continue;
            }
            if prev_time.is_none_or(|prev| frame.sim_time > prev + 1e-12) {
                prev_time = Some(frame.sim_time);
                eligible.push(frame.as_ref());
            }
        }
        let tail_start = eligible.len().saturating_sub(cap);
        let mut tail_results = Vec::with_capacity(cap.min(eligible.len()));
        for &frame in &eligible[tail_start..] {
            if let Ok(mix) = eval(frame, cutoff) {
                tail_results.push(mix);
            }
        }
        if tail_results.len() < cap && tail_start > 0 {
            let needed = cap - tail_results.len();
            let mut prefix_results = Vec::with_capacity(needed);
            for &frame in eligible[..tail_start].iter().rev() {
                if let Ok(mix) = eval(frame, cutoff) {
                    prefix_results.push(mix);
                    if prefix_results.len() == needed {
                        break;
                    }
                }
            }
            prefix_results.reverse();
            prefix_results.extend(tail_results);
            return (prefix_results, Some(cutoff));
        }
        return (tail_results, Some(cutoff));
    }

    let mut history = Vec::new();
    for frame in frames {
        if frame.len() > max_heavy || frame.species_names.len() < 2 || !frame.sim_time.is_finite() {
            continue;
        }
        if let Ok(mix) = eval(frame, cutoff) {
            if history
                .last()
                .is_none_or(|p: &MixingFrame| mix.time > p.time + 1e-12)
            {
                history.push(mix);
            }
        }
    }
    (history, Some(cutoff))
}
