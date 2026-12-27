//! Benchmark XYZ output with input preparation and verification outside the timer.
//! Run with cargo run --release -p hive-analytics --example xyz_bench
use std::time::Instant;

use hive_analytics::{read_extended_xyz_frame, write_extended_xyz};
use hive_core::{BoundaryMode, SimulationConfig};

#[path = "../src/test_support.rs"]
mod test_support;

fn main() -> anyhow::Result<()> {
    const COUNT: usize = 100_000;
    let dir = tempfile::tempdir()?;
    let config = SimulationConfig::default();
    let coordinates = (0..COUNT)
        .map(|i| [(i % 250) as f32 * 0.157, (i / 250) as f32 * 0.087, 0.])
        .collect();
    let mut frame =
        test_support::make_snap(coordinates, false, BoundaryMode::Periodic, [50., 50., 0.]);
    for (i, v) in frame.velocities.iter_mut().enumerate() {
        let phase = i as f32 * 0.01;
        *v = [phase.sin(), phase.cos(), 0.];
        frame.forces[i] = [0.12 * v[0], -0.125 * v[1], 0.];
        frame.potential_energies[i] = v[0] * v[1];
        frame.orig_ids[i] = ((i * 7919 + 17) % COUNT) as u32;
    }
    for name in ["frame.xyz", "frame.xyz.gz"] {
        let file = dir.path().join(name);
        let mut times = Vec::new();
        for trial in 0..8 {
            let start = Instant::now();
            write_extended_xyz(&file, &frame, &config, None, None, false)?;
            if trial > 0 {
                times.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        times.sort_by(f64::total_cmp);
        let (_, saved) = read_extended_xyz_frame(&file, None)?;
        let saved = saved.snapshot;
        assert!(saved.orig_ids.iter().copied().eq(0..COUNT as u32));
        let drift = frame
            .orig_ids
            .iter()
            .enumerate()
            .filter(|&(i, &id)| frame.velocities[i] != saved.velocities[id as usize])
            .count();
        println!(
            "{name} median {:.3} ms, {} bytes, {drift} velocities changed",
            times[3],
            file.metadata()?.len()
        );
    }
    Ok(())
}
