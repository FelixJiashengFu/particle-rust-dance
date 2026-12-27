//! Run with `cargo run --release -p hive-analytics --example hydrate_bench`.
//! Measure hydration of already parsed single-species trajectories with explicit
//! unwrapped positions. Keep cloning, parsing and order calculations out of the timer.
use std::time::Instant;

use hive_analytics::{
    hydrate_trajectory, ExtendedXyzFrame, OrderHydrationPolicy, TrajectoryHydrationOptions,
};
use hive_core::BoundaryMode;

#[path = "../src/test_support.rs"]
mod test_support;

fn main() {
    const PARTICLES: usize = 16_384;
    const FRAMES: u64 = 64;
    let data: Vec<_> = (0..FRAMES)
        .map(|step| {
            let positions = (0..PARTICLES)
                .map(|i| {
                    [
                        (i % 128) as f32 + step as f32 / 128.0,
                        (i / 128) as f32,
                        0.0,
                    ]
                })
                .collect();
            let mut snapshot = test_support::make_snap(
                positions,
                false,
                BoundaryMode::Periodic,
                [128.0, 128.0, 0.0],
            );
            snapshot.step = step;
            snapshot.sim_time = step as f64;
            ExtendedXyzFrame {
                snapshot,
                order: None,
                order_complete: false,
                has_explicit_time: true,
                has_unwrapped_positions: true,
                has_velocities: true,
                has_box: true,
                has_boundary: true,
                has_mixed_boundary: false,
            }
        })
        .collect();
    let options = TrajectoryHydrationOptions {
        order_policy: OrderHydrationPolicy::Skip,
        ..Default::default()
    };
    let mut times = Vec::new();
    for i in 0..12 {
        let input = data.clone();
        let start = Instant::now();
        let hydrated = hydrate_trajectory(input, &options).unwrap();
        let elapsed = start.elapsed();
        assert!(!hydrated.reconstructed_unwrapped_positions);
        assert_eq!(
            hydrated.msd_tracker.latest().unwrap().msd,
            (63.0f32 / 128.0).powi(2)
        );
        if i != 0 {
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    println!(
        "{FRAMES} frames x {PARTICLES} particles. Median {:?} over 11 runs. Range {:?} to {:?}",
        times[5], times[0], times[10]
    );
}
