//! Wall time of completed steps. All repeats start at one exact warm state.
use std::time::Instant;

use anyhow::{ensure, Result};
use hive_core::{ensure_valid_config, RuntimeOverrides, SimulationConfig};
use serde::Serialize;

use super::{json_report, SimBackend};
use crate::cli::{BackendChoice, BenchArgs};
use crate::config_io::{load_config_source, scale_benchmark_config};
use crate::orchestration::step_chunked;
use crate::study_bundle::sha256_hex;

#[derive(Serialize)]
struct Measurement {
    count: usize,
    hardware: String,
    cpu_threads: Option<usize>,
    initial_box: [f32; 3],
    elapsed_ms: Vec<f64>,
    min_ms: f64,
    median_ms: f64,
    max_ms: f64,
    ms_per_step: f64,
    million_particle_steps_per_second: f64,
    final_state_sha256: Option<String>,
    /// Present for a neighbor list that is kept over several steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    neighbor_list: Option<ListUse>,
}

#[derive(Serialize)]
struct ListUse {
    /// In the timed steps of the last repeat.
    builds: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    longest_row: Option<u32>,
}

/// What happened to the list since it had been built `before` times.
fn list_use(sim: &SimBackend<'_>, before: u64) -> Result<Option<ListUse>> {
    Ok(sim.neighbor_list()?.map(|(builds, longest_row)| ListUse {
        builds: builds.saturating_sub(before),
        longest_row,
    }))
}

fn measure(cfg: &SimulationConfig, args: &BenchArgs, warmup: u32) -> Result<Measurement> {
    ensure_valid_config(cfg)?;
    let mut sim = SimBackend::try_new(cfg, args.backend, args.seed, &RuntimeOverrides::default())?;
    let count = sim.particle_count();
    ensure!(count > 0, "a benchmark needs at least one particle");
    sim.step(warmup);
    sim.wait()?;
    let initial_box = sim
        .config()
        .simulation
        .size
        .as_array(sim.config().simulation.three_dimensions);
    let start = (args.repeats > 1).then(|| sim.engine_state()).transpose()?;
    let mut elapsed_ms = Vec::new();
    let mut digest = None;
    let mut neighbor_list = None;
    for trial in 1..=args.repeats {
        if let Some(state) = &start {
            sim.restore_engine_state(state)?;
            sim.wait()?;
        }
        let before = sim.step_count();
        let builds = sim.neighbor_list()?.map_or(0, |(builds, _)| builds);
        let t0 = Instant::now();
        step_chunked(args.steps, |c| sim.step(c));
        sim.wait()?;
        let elapsed = t0.elapsed().as_secs_f64() * 1e3;
        ensure!(
            sim.step_count().checked_sub(before) == Some(args.steps),
            "benchmark did not advance by the requested number of steps"
        );
        ensure!(
            elapsed > 0.0,
            "increase --steps to resolve the elapsed time"
        );
        elapsed_ms.push(elapsed);
        neighbor_list = list_use(&sim, builds)?;
        if start.is_some() || args.out_json.is_some() {
            let hash = sha256_hex(&sim.engine_state()?.to_bytes());
            ensure!(
                digest.get_or_insert_with(|| hash.clone()) == &hash,
                "final state differs at repeat {trial} for {count} particles"
            );
        }
    }
    let mut sorted = elapsed_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median_ms = (sorted[(n - 1) / 2] + sorted[n / 2]) * 0.5;
    let ms_per_step = median_ms / args.steps as f64;
    Ok(Measurement {
        count,
        initial_box,
        hardware: sim.hardware(),
        cpu_threads: args
            .backend
            .cpu_engine()
            .map(|_| rayon::current_num_threads()),
        elapsed_ms,
        min_ms: sorted[0],
        median_ms,
        max_ms: sorted[n - 1],
        ms_per_step,
        million_particle_steps_per_second: count as f64 / (ms_per_step * 1000.0),
        final_state_sha256: digest,
        neighbor_list,
    })
}

fn default_benchmark(backend: BackendChoice) -> &'static str {
    // The ordinary benchmark has no cutoff and would be quadratic on the
    // double-precision backends. Start those on a finite-range NVE example.
    if backend
        .cpu_engine()
        .is_some_and(hive_core::CpuEngine::uses_f64)
    {
        "32_nve_precision"
    } else {
        "10_benchmark_100k"
    }
}

/// With --config keep the user's exact lattice. Preset sweeps retain the
/// historical count scaling and output format for single measurements.
pub fn cmd_bench(args: BenchArgs) -> Result<()> {
    ensure!(
        args.repeats > 0 && args.steps > 0,
        "steps and repeats must be positive"
    );
    if let Some(path) = &args.out_json {
        ensure!(
            !path.try_exists()?,
            "report exists at {}. Choose a new file",
            path.display()
        );
    }
    let loaded = load_config_source(
        args.config.as_deref(),
        args.preset.as_deref(),
        default_benchmark(args.backend),
    )?;
    let base = &loaded.config;
    let label = loaded.preset_id.as_deref().unwrap_or(&base.name);
    let backend = args.backend.label();
    let default_warmup = if args.backend == BackendChoice::Gpu {
        5
    } else {
        2
    };
    let warmup = args.warmup.unwrap_or(default_warmup);
    println!(
        "Benchmarking `{label}` ({:?}, {} steps per count)",
        args.backend, args.steps
    );
    if args.repeats > 1 {
        println!(
            "Median of {} repeats after {warmup} warmup steps. Checking final state equality.",
            args.repeats
        );
    }
    println!(
        "{:<10} {:<8} {:>8} {:>12} {:>12} {:>16}  DEVICE",
        "COUNT", "BACKEND", "STEPS", "WALL (ms)", "ms/step", "M p-steps/s"
    );
    println!("{}", "-".repeat(86));
    let counts = if args.config.is_some() {
        std::slice::from_ref(&base.simulation.count)
    } else {
        args.counts.as_slice()
    };
    let mut rows = Vec::new();
    for &count in counts {
        let cfg = scale_benchmark_config(base, count);
        let row = measure(&cfg, &args, warmup)?;
        let device = if args.backend.cpu_engine().is_some() {
            "CPU (Rayon)"
        } else {
            &row.hardware
        };
        println!(
            "{:<10} {:<8} {:>8} {:>12.2} {:>12.4} {:>16.2}  {}",
            row.count,
            backend,
            args.steps,
            row.median_ms,
            row.ms_per_step,
            row.million_particle_steps_per_second,
            device
        );
        if args.repeats > 1 {
            println!(
                "  range {:.3} .. {:.3} ms | state {}",
                row.min_ms,
                row.max_ms,
                row.final_state_sha256.as_deref().unwrap_or_default()
            );
        }
        if let Some(list) = &row.neighbor_list {
            let longest = list
                .longest_row
                .map(|n| format!(", at most {n} neighbors listed per particle"))
                .unwrap_or_default();
            println!(
                "  neighbor list built {} times in {} steps{longest}",
                list.builds, args.steps
            );
        }
        rows.push(row);
    }
    if let Some(path) = &args.out_json {
        json_report::publish(
            path,
            &serde_json::json!({
                "schema": "particle-dance.benchmark.v1", "version": env!("CARGO_PKG_VERSION"),
                "system": label, "config_sha256": sha256_hex(loaded.yaml_text.as_bytes()),
                "backend": backend, "seed": args.seed, "steps": args.steps,
                "warmup": warmup, "repeats": args.repeats, "measurements": rows,
            }),
        )?;
    }
    Ok(())
}
