//! CPU cost of forming a snapshot from a neighbor list or from GPU buffers already read back.
//! Run with cargo run --release -p hive-gpu --example snapshot_bench
use std::hint::black_box;
use std::time::{Duration, Instant};

use hive_core::{parse_yaml_config, try_init_particles, CpuSimulation, ParticleSnapshot};
use hive_gpu::build_particle_snapshot;

fn measure<T>(name: &str, prepare: impl Fn() -> T, sample: impl Fn(T) -> ParticleSnapshot) {
    let mut times = Vec::new();
    for trial in 0..24 {
        let input = prepare();
        let start = Instant::now();
        let frame = black_box(sample(input));
        let elapsed = start.elapsed();
        assert!(frame.orig_ids.iter().copied().eq(0..frame.len() as u32));
        if trial >= 3 {
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    let ms = |t: Duration| t.as_secs_f64() * 1e3;
    println!(
        "{name}: median {:.3} ms (p25 {:.3}, p75 {:.3})",
        ms(times[10]),
        ms(times[5]),
        ms(times[15])
    );
}

fn main() -> anyhow::Result<()> {
    let mut cfg = parse_yaml_config(include_str!("../../../tools/examples/neighbor-list.yml"))?;
    cfg.simulation.count = 100_000;
    cfg.simulation.initial_lattice = false;
    cfg.simulation.size = [50.0; 3].into();
    cfg.simulation.compensated_drift = true;
    let mut raw = try_init_particles(&cfg, 42)?;
    // A deterministic permutation, with the same index for the auxiliary record.
    for i in 0..raw.particles.len() {
        let j = (i * 7919 + 17) % raw.particles.len();
        raw.particles.swap(i, j);
        raw.aux.swap(i, j);
    }
    let sim = CpuSimulation::from_particles(&cfg, raw.particles.clone(), raw.aux.clone(), 42);
    println!(
        "{} particles, 21 timed samples after 3 warm-ups",
        sim.particle_count()
    );
    measure("CPU neighbor list", || (), |()| sim.snapshot());
    measure(
        "GPU host conversion",
        || (raw.particles.clone(), raw.aux.clone()),
        |(p, a)| build_particle_snapshot(p, a, &cfg, 0, 0.0),
    );
    Ok(())
}
