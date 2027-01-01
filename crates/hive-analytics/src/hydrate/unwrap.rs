//! Periodic minimum-image coordinate unwrapping for Extended XYZ trajectories that omit
//! explicit `unwrapped_pos` columns.

use std::collections::hash_map::Entry;
use std::collections::HashMap;

use anyhow::{bail, ensure, Result};
use hive_core::{BoundaryMode, ParticleSnapshot};

use crate::export::ExtendedXyzFrame;

#[derive(Clone, Copy)]
struct TrackedParticle {
    wrapped: [f32; 3],
    unwrapped: [f64; 3],
}

#[inline]
fn needs_unwrapping(frame: &ExtendedXyzFrame) -> bool {
    frame.snapshot.boundary == BoundaryMode::Periodic && !frame.has_unwrapped_positions
}

#[inline]
fn unwrap_particle(
    prev_wrapped: [f32; 3],
    prev_unwrapped: [f64; 3],
    curr_wrapped: [f32; 3],
    box_size: [f32; 3],
    periodic_axes: usize,
) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for d in 0..3 {
        if d < periodic_axes && box_size[d].is_finite() && box_size[d] > 0.0 {
            let l = box_size[d] as f64;
            let mut delta = curr_wrapped[d] as f64 - prev_wrapped[d] as f64;
            delta -= (delta / l).round() * l;
            out[d] = prev_unwrapped[d] + delta;
        } else {
            out[d] = curr_wrapped[d] as f64;
        }
    }
    out
}

fn dense_table_len(frames: &[ExtendedXyzFrame]) -> Option<usize> {
    let max_particles = frames
        .iter()
        .map(|frame| frame.snapshot.positions.len())
        .max()
        .unwrap_or(0);
    let dense_limit = max_particles.saturating_mul(2).max(1024);
    let mut max_oid = 0usize;
    for frame in frames {
        let positions_len = frame.snapshot.positions.len();
        if positions_len == 0 {
            continue;
        }
        let ids = &frame.snapshot.orig_ids;
        for &oid in &ids[..ids.len().min(positions_len)] {
            let oid_usize = oid as usize;
            if oid_usize >= dense_limit {
                return None;
            }
            max_oid = max_oid.max(oid_usize);
        }
        if ids.len() < positions_len {
            let fallback_max = positions_len - 1;
            if fallback_max >= dense_limit {
                return None;
            }
            max_oid = max_oid.max(fallback_max);
        }
    }
    max_oid.checked_add(1)
}

/// MSD and unwrapping use particle IDs as persistent keys. HIVE writes the IDs
/// in ascending order, so only a reordered frame needs a scratch vector.
pub(super) fn validate_particle_ids(frames: &[ExtendedXyzFrame]) -> Result<()> {
    let mut sorted = Vec::new();
    for frame in frames {
        let snapshot = &frame.snapshot;
        let ids = &snapshot.orig_ids;
        ensure!(
            ids.is_empty() || ids.len() == snapshot.len(),
            "incomplete particle IDs at step {}",
            snapshot.step
        );
        if ids.is_sorted_by(|a, b| a < b) {
            continue;
        }
        sorted.clear();
        sorted.extend_from_slice(ids);
        sorted.sort_unstable();
        if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
            bail!(
                "duplicate particle ID {} at step {}",
                pair[0],
                snapshot.step
            );
        }
    }
    Ok(())
}

/// Reconstructs continuous unwrapped coordinates for `BoundaryMode::Periodic` frames that lack
/// explicit `unwrapped_pos` columns by tracking each particle by `orig_id` across consecutive
/// frames and applying minimum-image unwrapping along periodic axes using `box_size`.
///
/// Returns `true` when at least one frame's unwrapped coordinates were reconstructed.
pub(super) fn reconstruct_periodic_unwrapped_positions(frames: &mut [ExtendedXyzFrame]) -> bool {
    // An explicit trajectory already contains every displacement. Avoid
    // allocating tracking state or scanning particles when no frame needs unwrapping.
    if frames.len() < 2 || !frames[1..].iter().any(needs_unwrapping) {
        return false;
    }

    if let Some(table_len) = dense_table_len(frames) {
        reconstruct_dense(frames, table_len);
    } else {
        reconstruct_sparse(frames);
    }

    true
}

fn reconstruct_dense(frames: &mut [ExtendedXyzFrame], table_len: usize) {
    let mut tracked = vec![None; table_len];
    seed_or_update_dense(&frames[0].snapshot, &mut tracked);

    for frame in &mut frames[1..] {
        let reconstruct = needs_unwrapping(frame);
        let snapshot = &mut frame.snapshot;
        if reconstruct {
            let periodic_axes = if snapshot.is_3d { 3 } else { 2 };
            let box_size = snapshot.box_size;
            let mut next_unwrapped = Vec::with_capacity(snapshot.positions.len());

            for (idx, &curr_wrapped) in snapshot.positions.iter().enumerate() {
                let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32) as usize;
                let slot = &mut tracked[oid];
                let curr_unwrapped = if let Some(prev) = slot {
                    let unwrapped = unwrap_particle(
                        prev.wrapped,
                        prev.unwrapped,
                        curr_wrapped,
                        box_size,
                        periodic_axes,
                    );
                    prev.wrapped = curr_wrapped;
                    prev.unwrapped = unwrapped;
                    unwrapped
                } else {
                    let unwrapped = [
                        curr_wrapped[0] as f64,
                        curr_wrapped[1] as f64,
                        curr_wrapped[2] as f64,
                    ];
                    *slot = Some(TrackedParticle {
                        wrapped: curr_wrapped,
                        unwrapped,
                    });
                    unwrapped
                };

                next_unwrapped.push([
                    curr_unwrapped[0] as f32,
                    curr_unwrapped[1] as f32,
                    curr_unwrapped[2] as f32,
                ]);
            }

            snapshot.unwrapped_positions = next_unwrapped;
        } else {
            seed_or_update_dense(snapshot, &mut tracked);
        }
    }
}

fn reconstruct_sparse(frames: &mut [ExtendedXyzFrame]) {
    let capacity = frames
        .iter()
        .map(|frame| frame.snapshot.positions.len())
        .max()
        .unwrap_or(0);
    let mut tracked: HashMap<u32, TrackedParticle> = HashMap::with_capacity(capacity);
    seed_or_update_sparse(&frames[0].snapshot, &mut tracked);

    for frame in &mut frames[1..] {
        let reconstruct = needs_unwrapping(frame);
        let snapshot = &mut frame.snapshot;
        if reconstruct {
            let periodic_axes = if snapshot.is_3d { 3 } else { 2 };
            let box_size = snapshot.box_size;
            let mut next_unwrapped = Vec::with_capacity(snapshot.positions.len());

            for (idx, &curr_wrapped) in snapshot.positions.iter().enumerate() {
                let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
                let curr_unwrapped = match tracked.entry(oid) {
                    Entry::Occupied(mut entry) => {
                        let prev = entry.get_mut();
                        let unwrapped = unwrap_particle(
                            prev.wrapped,
                            prev.unwrapped,
                            curr_wrapped,
                            box_size,
                            periodic_axes,
                        );
                        prev.wrapped = curr_wrapped;
                        prev.unwrapped = unwrapped;
                        unwrapped
                    }
                    Entry::Vacant(entry) => {
                        let unwrapped = [
                            curr_wrapped[0] as f64,
                            curr_wrapped[1] as f64,
                            curr_wrapped[2] as f64,
                        ];
                        entry.insert(TrackedParticle {
                            wrapped: curr_wrapped,
                            unwrapped,
                        });
                        unwrapped
                    }
                };

                next_unwrapped.push([
                    curr_unwrapped[0] as f32,
                    curr_unwrapped[1] as f32,
                    curr_unwrapped[2] as f32,
                ]);
            }

            snapshot.unwrapped_positions = next_unwrapped;
        } else {
            seed_or_update_sparse(snapshot, &mut tracked);
        }
    }
}

fn seed_or_update_dense(snapshot: &ParticleSnapshot, tracked: &mut [Option<TrackedParticle>]) {
    for (idx, &pos) in snapshot.positions.iter().enumerate() {
        let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32) as usize;
        let unwrapped = snapshot
            .unwrapped_positions
            .get(idx)
            .copied()
            .unwrap_or(pos);
        tracked[oid] = Some(TrackedParticle {
            wrapped: pos,
            unwrapped: [
                unwrapped[0] as f64,
                unwrapped[1] as f64,
                unwrapped[2] as f64,
            ],
        });
    }
}

fn seed_or_update_sparse(snapshot: &ParticleSnapshot, tracked: &mut HashMap<u32, TrackedParticle>) {
    for (idx, &pos) in snapshot.positions.iter().enumerate() {
        let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
        let unwrapped = snapshot
            .unwrapped_positions
            .get(idx)
            .copied()
            .unwrap_or(pos);
        tracked.insert(
            oid,
            TrackedParticle {
                wrapped: pos,
                unwrapped: [
                    unwrapped[0] as f64,
                    unwrapped[1] as f64,
                    unwrapped[2] as f64,
                ],
            },
        );
    }
}

#[cfg(test)]
mod tests;
