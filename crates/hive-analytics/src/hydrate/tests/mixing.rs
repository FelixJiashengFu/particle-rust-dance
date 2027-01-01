use std::sync::Arc;

use super::make_frame;
use crate::hydrate::{
    config_from_trajectory_frame, hydrate_trajectory, mixing::hydrate_mixing_history_with,
    MixingHydrationPolicy, OrderHydrationPolicy, TrajectoryHydrationOptions,
};
use crate::mixing::{mixing_snapshot, MixingFrame};
use hive_core::{BoundaryMode, ParticleSnapshot};

fn assert_mixing_frames_eq(actual: &[MixingFrame], expected: &[MixingFrame]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.step, e.step);
        assert_eq!(a.time.to_bits(), e.time.to_bits());
        assert_eq!(a.contacts, e.contacts);
        assert_eq!(a.unlike, e.unlike);
        assert_eq!(a.domains, e.domains);
        assert_eq!(a.largest_domain, e.largest_domain);
        assert_eq!(a.species_counts, e.species_counts);
        assert_eq!(a.largest_by_species, e.largest_by_species);
    }
}

#[test]
fn mixing_policy_skip_and_zero_capacities_never_evaluate_mixing_snapshot() {
    let parsed: Vec<_> = (0..6)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A", "B"],
                false,
            )
        })
        .collect();
    let cfg = config_from_trajectory_frame(&parsed[0].snapshot, "mix.xyz".into());
    let snaps: Vec<Arc<ParticleSnapshot>> = parsed
        .iter()
        .map(|f| Arc::new(f.snapshot.clone()))
        .collect();

    let cases = [
        TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Skip,
            ..Default::default()
        },
        TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(0),
            ..Default::default()
        },
        TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_history_capacity: Some(0),
            ..Default::default()
        },
        TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(16),
            mixing_history_capacity: Some(0),
            ..Default::default()
        },
    ];

    for opts in &cases {
        let hydrated = hydrate_trajectory(parsed.clone(), opts).expect("hydrate trajectory");
        assert!(hydrated.mixing_history.is_empty());
        assert!(hydrated.mixing_cutoff.is_none());

        let mut eval_count = 0usize;
        let (history, cutoff) = hydrate_mixing_history_with(&snaps, &cfg, opts, |snap, c| {
            eval_count += 1;
            mixing_snapshot(snap, c)
        });
        assert!(history.is_empty());
        assert!(cutoff.is_none());
        assert_eq!(eval_count, 0);
    }
}

#[test]
fn mixing_policy_latest_and_capacity_match_all_with_prefix_drain() {
    let mut parsed: Vec<_> = (0..10)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A", "B"],
                false,
            )
        })
        .collect();

    // Duplicate timestamp within 1e-12 tolerance.
    parsed[3].snapshot.sim_time = parsed[2].snapshot.sim_time + 5e-13;
    // Exact duplicate timestamp.
    parsed[6].snapshot.sim_time = parsed[5].snapshot.sim_time;
    // Non-finite timestamp.
    parsed[7].snapshot.sim_time = f64::NAN;

    let all = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::All,
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate all");
    assert_eq!(all.mixing_history.len(), 7);
    assert_eq!(all.mixing_cutoff, Some(2.5));

    let cap = 4usize;
    let expected = &all.mixing_history[all.mixing_history.len() - cap..];

    let latest = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(cap),
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate latest");
    assert_mixing_frames_eq(&latest.mixing_history, expected);
    assert_eq!(latest.mixing_cutoff, Some(2.5));

    let legacy_cap = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_history_capacity: Some(cap),
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate legacy capacity");
    assert_mixing_frames_eq(&legacy_cap.mixing_history, expected);

    // Effective capacity is the minimum of mixing_policy and mixing_history_capacity.
    let min_from_legacy = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(cap + 5),
            mixing_history_capacity: Some(cap),
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate min from legacy");
    assert_mixing_frames_eq(&min_from_legacy.mixing_history, expected);

    let min_from_policy = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(cap),
            mixing_history_capacity: Some(cap + 5),
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate min from policy");
    assert_mixing_frames_eq(&min_from_policy.mixing_history, expected);
}

#[test]
fn mixing_policy_latest_skips_prefix_frames_regression() {
    let parsed: Vec<_> = (0..12)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A", "B"],
                false,
            )
        })
        .collect();
    let cfg = config_from_trajectory_frame(&parsed[0].snapshot, "prefix.xyz".into());
    let snaps: Vec<Arc<ParticleSnapshot>> = parsed
        .iter()
        .map(|f| Arc::new(f.snapshot.clone()))
        .collect();

    let cap = 4usize;
    let opts = TrajectoryHydrationOptions {
        mixing_cutoff: Some(2.5),
        mixing_policy: MixingHydrationPolicy::Latest(cap),
        order_policy: OrderHydrationPolicy::Skip,
        ..Default::default()
    };

    let mut evaluated_steps = Vec::new();
    let (history, cutoff) = hydrate_mixing_history_with(&snaps, &cfg, &opts, |snap, c| {
        evaluated_steps.push(snap.step);
        mixing_snapshot(snap, c)
    });
    assert_eq!(cutoff, Some(2.5));
    assert_eq!(history.len(), cap);
    assert_eq!(evaluated_steps, vec![80, 90, 100, 110]);
    let history_steps: Vec<u64> = history.iter().map(|f| f.step).collect();
    assert_eq!(history_steps, vec![80, 90, 100, 110]);
}

#[test]
fn mixing_policy_latest_falls_back_to_earlier_eligible_frames_on_tail_error() {
    let mut parsed: Vec<_> = (0..8)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A", "B"],
                false,
            )
        })
        .collect();

    // Corrupt two frames in the trailing 4 so mixing_snapshot returns Err on them.
    parsed[5].snapshot.positions[0][0] = f32::NAN;
    parsed[6].snapshot.positions[0][1] = f32::INFINITY;

    let cap = 4usize;
    let all = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::All,
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate all with invalid tail frames");
    let expected = &all.mixing_history[all.mixing_history.len() - cap..];

    let latest = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(cap),
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("hydrate latest with fallback");

    assert_mixing_frames_eq(&latest.mixing_history, expected);
    let steps: Vec<u64> = latest.mixing_history.iter().map(|f| f.step).collect();
    assert_eq!(steps, vec![20, 30, 40, 70]);

    // Verify we only scanned back far enough to backfill the 2 failed tail frames (not steps 0 or 10).
    let cfg = config_from_trajectory_frame(&parsed[0].snapshot, "fallback.xyz".into());
    let snaps: Vec<Arc<ParticleSnapshot>> = parsed
        .iter()
        .map(|f| Arc::new(f.snapshot.clone()))
        .collect();
    let opts = TrajectoryHydrationOptions {
        mixing_cutoff: Some(2.5),
        mixing_policy: MixingHydrationPolicy::Latest(cap),
        order_policy: OrderHydrationPolicy::Skip,
        ..Default::default()
    };
    let mut evaluated_steps = Vec::new();
    let (history, _) = hydrate_mixing_history_with(&snaps, &cfg, &opts, |snap, c| {
        evaluated_steps.push(snap.step);
        mixing_snapshot(snap, c)
    });
    assert_eq!(history.len(), 4);
    assert_eq!(evaluated_steps, vec![40, 50, 60, 70, 30, 20]);
}

#[test]
fn mixing_policy_respects_max_heavy_particles_filter() {
    let parsed: Vec<_> = (0..5)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A", "B"],
                false,
            )
        })
        .collect();

    // make_frame creates 8 particles; max_heavy_particles = 4 should filter all frames out.
    let hydrated = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            mixing_cutoff: Some(2.5),
            mixing_policy: MixingHydrationPolicy::Latest(3),
            order_policy: OrderHydrationPolicy::EmbeddedOrRecompute {
                max_heavy_particles: 4,
            },
            ..Default::default()
        },
    )
    .expect("hydrate with heavy guard");
    assert!(hydrated.mixing_history.is_empty());
    assert_eq!(hydrated.mixing_cutoff, Some(2.5));
}

#[test]
fn failed_frames_do_not_hide_a_valid_replacement_at_the_same_time() {
    for times in [[0., 1., 1., 2.], [0., 3., 1., 2.]] {
        let mut frames: Vec<_> = times
            .into_iter()
            .enumerate()
            .map(|(i, time)| {
                make_frame(i as u64, time, BoundaryMode::Periodic, &["A", "B"], false).snapshot
            })
            .collect();
        frames[1].positions[0][0] = f32::NAN;
        let cfg = config_from_trajectory_frame(&frames[0], "nonmonotonic.xyz".into());
        let snaps: Vec<_> = frames.into_iter().map(Arc::new).collect();
        let load = |mixing_policy| {
            let opts = TrajectoryHydrationOptions {
                mixing_cutoff: Some(2.5),
                mixing_policy,
                ..Default::default()
            };
            hydrate_mixing_history_with(&snaps, &cfg, &opts, mixing_snapshot).0
        };
        let all = load(MixingHydrationPolicy::All);
        let latest = load(MixingHydrationPolicy::Latest(2));
        assert_eq!(all.iter().map(|f| f.step).collect::<Vec<_>>(), [0, 2, 3]);
        assert_mixing_frames_eq(&latest, &all[1..]);
    }
}
