//! Timings for long runs. Use `cargo run --release -p hive-analytics --example sampling_bench`.
use std::hint::black_box;
use std::time::{Duration, Instant};

use hive_analytics::{MsdPoint, MsdTracker, ThermoHistory, ThermoPoint};
use hive_core::BoundaryMode;

#[path = "../src/test_support.rs"]
mod test_support;

fn measure(name: &str, mut run: impl FnMut() -> Duration) {
    run();
    let mut times = [Duration::ZERO; 9];
    for t in &mut times {
        *t = run();
    }
    times.sort_unstable();
    let ms = |i: usize| 1000. * times[i].as_secs_f64();
    println!(
        "{name} median {:.3} ms (p25 {:.3}, p75 {:.3})",
        ms(4),
        ms(2),
        ms(6)
    );
}

fn main() {
    const N: usize = 100_000;
    let positions = (0..N)
        .map(|i| [(i % 250) as f32, (i / 250) as f32, 0.])
        .collect();
    let mut frame =
        test_support::make_snap(positions, false, BoundaryMode::Periodic, [250., 400., 0.]);
    // Permute storage order without changing identities. Every particle moves by [1, 2].
    let mut tracker = MsdTracker::new();
    tracker.reset(&frame);
    for i in 0..N {
        let id = (i * 7919 + 17) % N;
        frame.orig_ids[i] = id as u32;
        let [x, y, _] = frame.positions[id];
        frame.unwrapped_positions[i] = [x + 1., y + 2., 0.];
    }
    measure("32 MSD samples of 100k particles", || {
        let start = Instant::now();
        for _ in 0..32 {
            frame.sim_time += 0.5;
            let point = tracker.sample(black_box(&frame));
            assert_eq!(point.msd, 5.);
        }
        start.elapsed()
    });
    measure("10 checkpoint origins of 100k particles", || {
        let start = Instant::now();
        for _ in 0..10 {
            black_box(tracker.origin().unwrap());
        }
        start.elapsed()
    });
    measure("8192 appends to full 4096-point histories", || {
        let mut thermo = ThermoHistory::new(4096);
        let mut msd = MsdTracker::with_capacity(4096);
        let mut start = Instant::now();
        for step in 0..12288 {
            if step == 4096 {
                start = Instant::now();
            }
            let time = step as f64;
            thermo.push_monotonic(ThermoPoint {
                step,
                time,
                ..Default::default()
            });
            msd.push_sample(MsdPoint {
                time,
                msd: 0.,
                diffusion_coeff: 0.,
                per_species_msd: vec![],
                per_species_diffusion: vec![],
            });
        }
        let elapsed = start.elapsed();
        assert_eq!(black_box(thermo.points())[0].step, 8192);
        assert_eq!(black_box(msd.history())[0].time, 8192.);
        elapsed
    });
}
