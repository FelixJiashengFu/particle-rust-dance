//! Time completed GPU trajectories, excluding setup, compilation and state transfer.
//! Use the same adapter, driver, config and build options for both measurements.
use std::env;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use hive_core::{ensure_valid_config, parse_yaml_config};
use hive_gpu::GpuSimulation;

fn synchronize(sim: &GpuSimulation) -> Result<()> {
    sim.device().poll(wgpu::PollType::wait_indefinitely())?;
    ensure!(sim.fault().is_none(), "GPU error: {:?}", sim.fault());
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let file = args
        .next()
        .context("expected CONFIG.yml [steps] [repeats] [state.bin]")?;
    let steps: u32 = args.next().as_deref().unwrap_or("500").parse()?;
    let repeats: usize = args.next().as_deref().unwrap_or("5").parse()?;
    let save = args.next();
    ensure!(args.next().is_none() && steps > 0 && repeats > 0);
    let cfg = parse_yaml_config(&std::fs::read_to_string(file)?)?;
    ensure_valid_config(&cfg)?;
    let mut sim = GpuSimulation::new_headless(&cfg, 42)?;
    eprintln!("Adapter: {:?}", sim.adapter_info());
    sim.step(10);
    let start = sim.engine_state()?;
    let mut reference = Vec::new();
    println!("count,steps,trial,ms_step,million_particle_steps_per_s");
    for trial in 1..=repeats {
        sim.restore_engine_state(&start)?;
        synchronize(&sim)?;
        let begin = Instant::now();
        sim.step(steps);
        synchronize(&sim)?;
        let ms = begin.elapsed().as_secs_f64() * 1000.0 / f64::from(steps);
        let bytes = sim.engine_state()?.to_bytes();
        if trial == 1 {
            reference = bytes;
        } else {
            ensure!(bytes == reference, "trajectory changed on trial {trial}");
        }
        let count = sim.particle_count();
        let mpps = f64::from(count) / (1000.0 * ms);
        println!("{count},{steps},{trial},{ms:.7},{mpps:.4}");
    }
    if let Some(path) = save {
        use std::io::Write;
        std::fs::File::create_new(path)?.write_all(&reference)?;
    }
    Ok(())
}
