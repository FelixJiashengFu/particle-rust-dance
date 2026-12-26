//! Benchmark fixed-length trajectories and optionally save their exact final states.
//! Run both builds with the same thread count, hardware and input files.
use std::env;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use hive_core::{ensure_valid_config, parse_yaml_config, CpuSimulation};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let file = args
        .next()
        .context("expected CONFIG.yml [steps] [repeats] [state.bin]")?;
    let steps: u32 = args.next().as_deref().unwrap_or("200").parse()?;
    let repeats: usize = args.next().as_deref().unwrap_or("5").parse()?;
    let save = args.next();
    ensure!(args.next().is_none() && steps > 0 && repeats > 0);
    let cfg = parse_yaml_config(&std::fs::read_to_string(&file)?)?;
    ensure_valid_config(&cfg)?;
    let mut sim = CpuSimulation::try_new(&cfg, 42)?;
    sim.step(10);
    let start = sim.engine_state();
    let mut reference = Vec::new();
    let mut samples = Vec::new();
    for trial in 0..repeats {
        sim.restore_engine_state(&start)?;
        let begin = Instant::now();
        sim.step(steps);
        let seconds = begin.elapsed().as_secs_f64();
        let bytes = sim.engine_state().to_bytes();
        if trial == 0 {
            reference = bytes;
        } else {
            ensure!(
                bytes == reference,
                "trajectory changed on repeat {}",
                trial + 1
            );
        }
        samples.push(seconds * 1000.0 / f64::from(steps));
    }
    if let Some(path) = save {
        use std::io::Write;
        std::fs::File::create_new(path)?.write_all(&reference)?;
    }
    samples.sort_by(f64::total_cmp);
    let median = (samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2.0;
    let name = Path::new(&file)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy();
    let count = sim.particle_count();
    let threads = rayon::current_num_threads();
    let mpps = f64::from(count) / (1000.0 * median);
    println!(
        "case,count,threads,steps,repeats,min_ms,median_ms,max_ms,million_particle_steps_per_s"
    );
    println!(
        "{name},{count},{threads},{steps},{repeats},{:.6},{median:.6},{:.6},{mpps:.4}",
        samples[0],
        samples[repeats - 1]
    );
    Ok(())
}
