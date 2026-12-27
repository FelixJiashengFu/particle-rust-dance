use super::*;
use crate::test_support::make_snap;
use hive_core::BoundaryMode;

#[test]
fn origin_and_samples_survive_spatial_reordering_new_particles_and_sparse_ids() {
    for ids in [[2, 0, 1], [u32::MAX, 3, 0], [2, 2, 1]] {
        let mut snap = make_snap(
            vec![[4., 0., 1.], [2., 0., 2.], [9., 0., 3.]],
            true,
            BoundaryMode::Periodic,
            [16.; 3],
        );
        snap.orig_ids = ids.to_vec();
        let mut tracker = MsdTracker::new();
        tracker.sample(&snap);
        let origin = tracker.origin().unwrap();
        let mut reference = std::collections::BTreeMap::new();
        for (id, pos) in ids.into_iter().zip(&snap.positions) {
            reference.insert(id, *pos);
        }
        assert_eq!(origin.positions, reference.into_iter().collect::<Vec<_>>());
        let mut resumed = MsdTracker::restored(Some(origin), tracker.history().to_vec(), 2);
        snap.orig_ids = vec![1_000_000, ids[2], ids[1]];
        snap.unwrapped_positions = vec![[0.; 3], [10., 0., 4.], [2., 1., 2.]];
        snap.sim_time = 1.;
        let a = tracker.sample(&snap);
        let b = resumed.sample(&snap);
        assert_eq!(a, b);
        assert_eq!(a.msd, 1.5);
        assert_eq!(a.diffusion_coeff, 0.25);
        tracker.clear();
        assert!(tracker.origin().is_none());
    }
}

#[test]
fn invalid_time_cannot_initialize_or_extend_a_displacement_history() {
    let mut snap = make_snap(vec![[2., 0., 0.]], false, BoundaryMode::Periodic, [16.; 3]);
    let mut tracker = MsdTracker::new();
    snap.sim_time = f64::NAN;
    tracker.sample(&snap);
    assert!(!tracker.is_initialized());
    assert!(tracker.history().is_empty());
    snap.sim_time = 5.;
    let first = tracker.sample(&snap);
    snap.sim_time = f64::INFINITY;
    assert_eq!(tracker.sample(&snap), first);
    assert_eq!(tracker.history(), [first]);
}

#[test]
fn a_restored_tracker_continues_from_the_same_origin() {
    let at = |x: f32, time: f64| {
        let positions = vec![[x, 0.0, 0.0], [0.0, 2.0 * x, 0.0]];
        let mut snap = make_snap(positions, false, BoundaryMode::Periodic, [50.0; 3]);
        snap.orig_ids = vec![9, 4];
        snap.sim_time = time;
        snap
    };
    let mut tracker = MsdTracker::with_capacity(8);
    assert_eq!(tracker.origin(), None);
    tracker.sample(&at(1.0, 0.5));
    tracker.sample(&at(2.0, 1.0));

    let origin = tracker.origin().expect("sampled before");
    assert_eq!(origin.positions[0], (4, [0.0, 2.0, 0.0]));
    let mut restored = MsdTracker::restored(Some(origin), tracker.history().to_vec(), 8);
    // Displacements 2 and 4 since the origin.
    assert_eq!(restored.sample(&at(3.0, 1.5)).msd, 10.0);
    tracker.sample(&at(3.0, 1.5));
    assert_eq!(restored.history(), tracker.history());
    assert_eq!(restored.origin_time(), 0.5);
}

fn msd_at(time: f64, msd: f32) -> MsdPoint {
    MsdPoint {
        time,
        msd,
        diffusion_coeff: msd * 0.25,
        per_species_msd: Vec::new(),
        per_species_diffusion: Vec::new(),
    }
}

#[test]
fn msd_tracker_at_time_handles_empty_matches_ties_bounds_and_non_finite() {
    let mut tracker = MsdTracker::with_capacity(4);
    assert_eq!(tracker.at_time(0.0), None);
    assert_eq!(tracker.at_time(f64::NAN), None);

    tracker.push_sample(msd_at(1.0, 0.1));
    assert_eq!(tracker.at_time(0.0).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(1.0).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(5.0).map(|p| p.msd), Some(0.1));

    tracker.push_sample(msd_at(2.0, 0.2));
    tracker.push_sample(msd_at(4.0, 0.4));
    tracker.push_sample(msd_at(10.0, 1.0));

    // Exact matches
    assert_eq!(tracker.at_time(1.0).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(2.0).map(|p| p.msd), Some(0.2));
    assert_eq!(tracker.at_time(4.0).map(|p| p.msd), Some(0.4));
    assert_eq!(tracker.at_time(10.0).map(|p| p.msd), Some(1.0));

    // Nearest neighbor
    assert_eq!(tracker.at_time(1.4).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(1.6).map(|p| p.msd), Some(0.2));
    assert_eq!(tracker.at_time(6.9).map(|p| p.msd), Some(0.4));
    assert_eq!(tracker.at_time(7.1).map(|p| p.msd), Some(1.0));

    // Exact midpoint tie picks the earlier sample deterministically
    assert_eq!(tracker.at_time(1.5).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(3.0).map(|p| p.msd), Some(0.2));
    assert_eq!(tracker.at_time(7.0).map(|p| p.msd), Some(0.4));

    // Out-of-range clamping
    assert_eq!(tracker.at_time(-10.0).map(|p| p.msd), Some(0.1));
    assert_eq!(tracker.at_time(99.0).map(|p| p.msd), Some(1.0));

    // Capacity eviction clamps earlier times to the oldest retained sample
    tracker.push_sample(msd_at(12.0, 1.2));
    assert_eq!(tracker.at_time(1.0).map(|p| p.msd), Some(0.2));

    // Non-finite inputs return None
    assert_eq!(tracker.at_time(f64::NAN), None);
    assert_eq!(tracker.at_time(f64::INFINITY), None);
    assert_eq!(tracker.at_time(f64::NEG_INFINITY), None);
}
