//! Periodic minimum-image coordinate unwrapping for Extended XYZ trajectories that omit
//! explicit `unwrapped_pos` columns.

use std::collections::HashMap;

use anyhow::{bail, ensure, Result};
use hive_core::{BoundaryMode, ParticleSnapshot};

use crate::export::ExtendedXyzFrame;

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
    let needs_unwrapping = |frame: &ExtendedXyzFrame| {
        frame.snapshot.boundary == BoundaryMode::Periodic && !frame.has_unwrapped_positions
    };
    // An explicit trajectory already contains every displacement. Avoid
    // inserting every particle in every frame into a map we would never read.
    if !frames.iter().skip(1).any(needs_unwrapping) {
        return false;
    }

    let mut tracked: HashMap<u32, ([f32; 3], [f64; 3])> =
        HashMap::with_capacity(frames[0].snapshot.positions.len());
    seed_or_update_tracked(&frames[0].snapshot, &mut tracked);

    for frame in &mut frames[1..] {
        let reconstruct = needs_unwrapping(frame);
        let snapshot = &mut frame.snapshot;
        if reconstruct {
            let periodic_axes = if snapshot.is_3d { 3 } else { 2 };
            let box_size = snapshot.box_size;
            let mut next_unwrapped = Vec::with_capacity(snapshot.positions.len());

            for (idx, &curr_wrapped) in snapshot.positions.iter().enumerate() {
                let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
                let curr_unwrapped =
                    if let Some(&(prev_wrapped, prev_unwrapped)) = tracked.get(&oid) {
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
                    } else {
                        [
                            curr_wrapped[0] as f64,
                            curr_wrapped[1] as f64,
                            curr_wrapped[2] as f64,
                        ]
                    };

                tracked.insert(oid, (curr_wrapped, curr_unwrapped));
                next_unwrapped.push([
                    curr_unwrapped[0] as f32,
                    curr_unwrapped[1] as f32,
                    curr_unwrapped[2] as f32,
                ]);
            }

            snapshot.unwrapped_positions = next_unwrapped;
        } else {
            seed_or_update_tracked(snapshot, &mut tracked);
        }
    }

    true
}

fn seed_or_update_tracked(
    snapshot: &ParticleSnapshot,
    tracked: &mut HashMap<u32, ([f32; 3], [f64; 3])>,
) {
    for (idx, &pos) in snapshot.positions.iter().enumerate() {
        let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
        let unwrapped = snapshot
            .unwrapped_positions
            .get(idx)
            .copied()
            .unwrap_or(pos);
        tracked.insert(
            oid,
            (
                pos,
                [
                    unwrapped[0] as f64,
                    unwrapped[1] as f64,
                    unwrapped[2] as f64,
                ],
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use hive_core::BoundaryMode;

    use crate::export::read_extended_xyz_frames_from_reader;
    use crate::hydrate::{hydrate_trajectory, OrderHydrationPolicy, TrajectoryHydrationOptions};

    #[test]
    fn hydration_requires_unique_particle_ids_only_in_the_retained_frames() {
        let frame = |step, id| {
            format!(
                "3\nProperties=pos:R:3:orig_id:I:1 Step={step}\n0 0 0 10\n1 0 0 2\n2 0 0 {id}\n"
            )
        };
        let data = frame(0, 10) + &frame(1, u32::MAX) + &frame(2, u32::MAX);
        // Raw reads support files from tools where id is not a persistent key.
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(data)).unwrap();
        assert_eq!(frames[0].snapshot.orig_ids, [10, 2, 10]);
        let err = hydrate_trajectory(frames.clone(), &TrajectoryHydrationOptions::default())
            .expect_err("duplicate identities would corrupt the displacement origin");
        assert!(
            err.to_string().contains("duplicate particle ID 10"),
            "{err:#}"
        );

        let options = TrajectoryHydrationOptions {
            start_step: Some(1),
            ..Default::default()
        };
        let hydrated = hydrate_trajectory(frames, &options).unwrap();
        assert_eq!(hydrated.frames[1].orig_ids, [10, 2, u32::MAX]);
        assert_eq!(hydrated.msd_tracker.latest().unwrap().msd, 0.0);
    }

    #[test]
    fn hydrating_extxyz_without_time_preserves_msd_order_and_mixing_histories() {
        // 4 frames, 2 species (A, B), 6 particles in 2D periodic box, omitting time= and unwrapped_pos.
        let mut xyz = String::new();
        for f in 0..4 {
            let shift = f as f32 * 0.2;
            xyz.push_str("6\n");
            xyz.push_str(
                "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1\n",
            );
            let coords = [
                ("A", (1.0 + shift) % 10.0, 2.0, 0),
                ("B", (2.0 + shift) % 10.0, 2.0, 1),
                ("A", (1.5 + shift) % 10.0, 2.9, 2),
                ("B", (2.5 + shift) % 10.0, 2.9, 3),
                ("A", (1.0 + shift) % 10.0, 3.8, 4),
                ("B", (2.0 + shift) % 10.0, 3.8, 5),
            ];
            for (sp, x, y, id) in coords {
                xyz.push_str(&format!("{sp} {x:.4} {y:.4} 0.0 {id}\n"));
            }
        }

        let parsed = read_extended_xyz_frames_from_reader(Cursor::new(xyz)).expect("parse extxyz");
        let hydrated = hydrate_trajectory(
            parsed,
            &TrajectoryHydrationOptions {
                name: Some("no_time.xyz"),
                order_policy: OrderHydrationPolicy::EmbeddedOrRecompute {
                    max_heavy_particles: 64,
                },
                mixing_cutoff: Some(2.5),
                ..Default::default()
            },
        )
        .expect("hydrate trajectory without time=");

        assert!(hydrated.used_synthetic_timestamps);
        assert!(hydrated.reconstructed_unwrapped_positions);
        assert_eq!(hydrated.msd_tracker.history().len(), 4);
        assert_eq!(hydrated.order_history.len(), 4);
        assert_eq!(hydrated.mixing_history.len(), 4);
        let times: Vec<f64> = hydrated.frames.iter().map(|f| f.sim_time).collect();
        assert_eq!(times, vec![0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn hydrating_periodic_trajectory_without_unwrapped_pos_reconstructs_continuous_msd() {
        // 3D periodic box 10x10x10; two particles cross boundaries in +x and -y, with reordered rows.
        // Particle 10: x = 9.5 -> 0.5 -> 1.5 (true dx = +1.0 per frame -> total +2.0)
        // Particle 20: y = 0.4 -> 9.6 -> 8.8 (true dy = -0.8 per frame -> total -1.6)
        let xyz = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=0 Time=0.0
Ar 9.5 5.0 5.0 10
Ar 5.0 0.4 5.0 20
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=1 Time=1.0
Ar 5.0 9.6 5.0 20
Ar 0.5 5.0 5.0 10
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=2 Time=2.0
Ar 1.5 5.0 5.0 10
Ar 5.0 8.8 5.0 20
";
        let parsed =
            read_extended_xyz_frames_from_reader(Cursor::new(xyz)).expect("parse periodic xyz");
        let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
            .expect("hydrate periodic trajectory");

        assert!(!hydrated.used_synthetic_timestamps);
        assert!(hydrated.reconstructed_unwrapped_positions);
        assert_eq!(hydrated.frames[0].boundary, BoundaryMode::Periodic);

        // Verify reconstructed unwrapped coordinates at final frame (frame 2).
        let f2 = &hydrated.frames[2];
        assert!((f2.unwrapped_positions[0][0] - 11.5).abs() < 1e-4);
        assert!((f2.unwrapped_positions[1][1] - (-1.2)).abs() < 1e-4);

        // Verify wrap-free MSD:
        // Frame 1: ((1.0)^2 + (-0.8)^2) / 2 = (1.0 + 0.64) / 2 = 0.82
        // Frame 2: ((2.0)^2 + (-1.6)^2) / 2 = (4.0 + 2.56) / 2 = 3.28
        let msd = hydrated.msd_tracker.history();
        assert_eq!(msd.len(), 3);
        assert!(msd[0].msd.abs() < 1e-6);
        assert!(
            (msd[1].msd - 0.82).abs() < 1e-4,
            "expected wrap-free MSD 0.82, got {}",
            msd[1].msd
        );
        assert!(
            (msd[2].msd - 3.28).abs() < 1e-4,
            "expected wrap-free MSD 3.28, got {}",
            msd[2].msd
        );
    }

    #[test]
    fn explicit_time_and_unwrapped_or_non_periodic_leave_provenance_false() {
        // Explicit time= and unwrapped_pos on periodic box -> both provenance flags false.
        let explicit_periodic = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3:id:I:1 Step=0 Time=0.0
Ar 9.5 0.0 0.0 9.5 0.0 0.0 0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3:id:I:1 Step=1 Time=0.5
Ar 0.5 0.0 0.0 10.5 0.0 0.0 0
";
        let parsed = read_extended_xyz_frames_from_reader(Cursor::new(explicit_periodic))
            .expect("parse explicit periodic");
        let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
            .expect("hydrate explicit periodic");
        assert!(!hydrated.used_synthetic_timestamps);
        assert!(!hydrated.reconstructed_unwrapped_positions);
        assert!((hydrated.msd_tracker.history()[1].msd - 1.0).abs() < 1e-5);

        // Non-periodic (SoftWall) without unwrapped_pos -> reconstructed_unwrapped_positions is false.
        let soft_wall = "\
1
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"F F F\" Properties=species:S:1:pos:R:3:id:I:1 Step=0 Time=0.0
Ar 1.0 2.0 0.0 0
1
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"F F F\" Properties=species:S:1:pos:R:3:id:I:1 Step=1 Time=0.5
Ar 2.0 2.0 0.0 0
";
        let parsed =
            read_extended_xyz_frames_from_reader(Cursor::new(soft_wall)).expect("parse soft wall");
        let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
            .expect("hydrate soft wall");
        assert!(!hydrated.used_synthetic_timestamps);
        assert!(!hydrated.reconstructed_unwrapped_positions);
        assert!((hydrated.msd_tracker.history()[1].msd - 1.0).abs() < 1e-5);
    }
}
