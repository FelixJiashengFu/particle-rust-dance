//! A common Studio workload, including frame delivery and a completion fence.
//! Each invocation creates one engine. No window, playback or analytics jobs are run.
use std::path::PathBuf;
use std::time::Instant;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use hive_core::{EngineState, GpuStatsOut, SimulationConfig};
use hive_gpu::GpuSimulation;
use serde::Serialize;

use crate::studio::engines::{EngineChoice, Live, DEMO};
use crate::study_bundle::sha256_hex;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Dynamics provider under test. Every choice uses the same wgpu display buffers.
    #[arg(long, value_enum, default_value_t)]
    engine: EngineChoice,
    /// Particles along each edge of the cubic LJ example. Count = side cubed.
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u32).range(5..=20))]
    side: u32,
    /// Initial lattice and velocity seed
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Steps before timing, in addition to --steps
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(0..=100_000))]
    warmup: u32,
    /// Timed integration steps
    #[arg(long, default_value_t = 400, value_parser = clap::value_parser!(u32).range(1..=1_000_000))]
    steps: u32,
    /// Steps per delivered frame. The final frame can be shorter.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=1000))]
    batch: u32,
    /// Absolute path to a trusted Python for OpenMM or LAMMPS (or use PARTICLE_DANCE_PYTHON)
    #[arg(long)]
    python: Option<PathBuf>,
    /// Include initial and final unwrapped coordinates and velocities in particle ID order
    #[arg(long, requires = "out_json")]
    coordinates: bool,
    /// Create a JSON report including individual batch times and energies
    #[arg(long)]
    out_json: Option<PathBuf>,
}

fn demo(side: u32) -> Result<SimulationConfig> {
    let mut cfg = hive_core::parse_yaml_config(DEMO)?;
    let s = &mut cfg.simulation;
    s.count = side.pow(3);
    let edge = (f64::from(s.size.width) * f64::from(side) / 6.0) as f32;
    s.size.width = edge;
    s.size.height = edge;
    s.size.depth = edge;
    hive_core::ensure_valid_config(&cfg)?;
    Ok(cfg)
}

#[derive(Serialize)]
struct Point {
    id: u32,
    xyz: [f32; 3],
    velocity: [f32; 3],
}

#[derive(Serialize)]
struct Endpoint {
    step: u64,
    time: f64,
    energy: f64,
    phase_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    particles: Option<Vec<Point>>,
}

fn endpoint(state: &EngineState, coordinates: bool) -> Result<Endpoint> {
    let mut energy = 0.;
    let mut points = Vec::with_capacity(state.particles.len());
    for (p, a) in state.particles.iter().zip(&state.aux) {
        let [x, y, z, inv_mass] = p.vel_inv_mass.map(f64::from);
        energy += (x * x + y * y + z * z) * 0.5 / inv_mass + f64::from(p.force_pot[3]);
        let [x, y, z, _] = a.unwrapped_local;
        let [u, v, w, _] = p.vel_inv_mass;
        ensure!(
            [x, y, z, u, v, w].into_iter().all(f32::is_finite),
            "Non-finite frame"
        );
        points.push(Point {
            id: p.orig_id(),
            xyz: [x, y, z],
            velocity: [u, v, w],
        });
    }
    points.sort_unstable_by_key(|p| p.id);
    ensure!(
        points.len() == state.particles.len()
            && points.iter().enumerate().all(|(i, p)| p.id as usize == i),
        "Inconsistent benchmark particle IDs"
    );
    ensure!(energy.is_finite(), "Non-finite energy");
    let mut bytes = Vec::with_capacity(points.len() * 28);
    for p in &points {
        bytes.extend(p.id.to_le_bytes());
        for value in p.xyz.into_iter().chain(p.velocity) {
            bytes.extend(value.to_le_bytes());
        }
    }
    Ok(Endpoint {
        step: state.step,
        time: state.sim_time,
        energy,
        phase_sha256: sha256_hex(&bytes),
        particles: coordinates.then_some(points),
    })
}

#[derive(Serialize)]
struct Batch {
    step: u64,
    steps: u32,
    submit_ms: f64,
    elapsed_ms: f64,
    energy: f64,
    kinetic: f64,
    potential: f64,
    virial: f64,
}

// Serialize the trace directly. Expanding every sample and coordinate into
// serde_json::Value first can cost several hundred MB for a long run.
#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    version: &'static str,
    engine: &'a str,
    provider: &'a str,
    adapter: &'a str,
    adapter_backend: String,
    adapter_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cuda_dispatch: Option<crate::studio::engines::CudaDispatch>,
    seed: u64,
    side: u32,
    count: u32,
    box_edge: f32,
    dt: f32,
    threads: usize,
    batch: u32,
    warmup: u32,
    steps: u32,
    device_ms: f64,
    activation_ms: f64,
    // Optional external samplers can select the integration interval. All
    // elapsed durations and rates below still use the monotonic clock.
    timed_start_unix_us: u64,
    timed_end_unix_us: u64,
    elapsed_ms: f64,
    steps_per_second: f64,
    initial: Endpoint,
    #[serde(rename = "final")]
    final_state: Endpoint,
    batches: Vec<Batch>,
}

fn milliseconds(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn wall_micros() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn run_batch(live: &mut Live, steps: u32) -> Result<Batch> {
    let before = live.gpu.step_count();
    let start = Instant::now();
    live.step(steps)?;
    let submit_ms = milliseconds(start);
    // All providers commit to the same GPU buffers. Block for those writes as well
    // as any asynchronous integration kernels before stopping the clock.
    let GpuStatsOut {
        sum_ke,
        sum_pe,
        sum_virial,
        ..
    } = live.gpu.readback_stats()?;
    let elapsed_ms = milliseconds(start);
    let step = live.gpu.step_count();
    let energy = f64::from(sum_ke) + f64::from(sum_pe);
    ensure!(
        step == before + u64::from(steps) && energy.is_finite() && sum_virial.is_finite(),
        "Invalid benchmark frame"
    );
    Ok(Batch {
        step,
        steps,
        submit_ms,
        elapsed_ms,
        energy,
        kinetic: f64::from(sum_ke),
        potential: f64::from(sum_pe),
        virial: f64::from(sum_virial),
    })
}

fn prepare(args: &Args) -> Result<(SimulationConfig, Option<PathBuf>)> {
    if let Some(path) = &args.out_json {
        ensure!(
            !path.try_exists()?,
            "Choose a new output file: {}",
            path.display()
        );
    }
    let cfg = demo(args.side)?;
    let s = &cfg.simulation;
    args.engine.check(&cfg, s.count)?;
    let python = args
        .python
        .clone()
        .or_else(|| std::env::var_os("PARTICLE_DANCE_PYTHON").map(PathBuf::from));
    if args.engine.needs_python() {
        ensure!(
            python
                .as_deref()
                .is_some_and(|p| p.is_absolute() && p.is_file()),
            "Select a trusted Python interpreter with --python"
        );
    }
    Ok((cfg, python))
}

pub fn run(args: Args) -> Result<()> {
    let (cfg, python) = prepare(&args)?;
    let s = &cfg.simulation;
    let setup = Instant::now();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, args.seed)?);
    let start_state = live.gpu.engine_state()?;
    let device_ms = milliseconds(setup);
    let initial = endpoint(&start_state, args.coordinates)?;
    let activate = Instant::now();
    live.select(args.engine, python.as_deref())?;
    live.gpu.readback_stats()?;
    let activation_ms = milliseconds(activate);
    let mut warm = args.warmup;
    while warm > 0 {
        let steps = warm.min(args.batch);
        run_batch(&mut live, steps)?;
        warm -= steps;
    }
    let mut remaining = args.steps;
    let frame_count = args.steps.div_ceil(args.batch);
    let mut batches = Vec::new();
    if args.out_json.is_some() {
        batches.reserve(frame_count as usize);
    }
    let mut elapsed_ms = 0.;
    let timed_start_unix_us = wall_micros();
    while remaining > 0 {
        let steps = remaining.min(args.batch);
        let sample = run_batch(&mut live, steps)?;
        elapsed_ms += sample.elapsed_ms;
        if args.out_json.is_some() {
            batches.push(sample);
        }
        remaining -= steps;
    }
    let timed_end_unix_us = wall_micros();
    let final_state = endpoint(&live.gpu.engine_state()?, args.coordinates)?;
    ensure!(
        elapsed_ms > 0.
            && live.current() == args.engine
            && final_state.step == u64::from(args.warmup + args.steps),
        "Benchmark did not complete"
    );
    let engine = args.engine.to_possible_value().context("Unknown engine")?;
    let rate = f64::from(args.steps) * 1000. / elapsed_ms;
    println!(
        "{} | {} particles | {} steps | {} frames | {:.3} ms | {:.2} steps/s | {}",
        engine.get_name(),
        s.count,
        args.steps,
        frame_count,
        elapsed_ms,
        rate,
        live.provider()
    );
    if let Some(path) = args.out_json {
        super::json_report::publish(
            &path,
            &Report {
                schema: "particle-dance.engine-bench.v1",
                version: env!("CARGO_PKG_VERSION"),
                engine: engine.get_name(),
                provider: live.provider(),
                adapter: live.gpu.adapter_name(),
                adapter_backend: format!("{:?}", live.gpu.adapter_info().backend),
                adapter_type: format!("{:?}", live.gpu.adapter_info().device_type),
                cuda_dispatch: live.cuda_dispatch(),
                seed: args.seed,
                side: args.side,
                count: s.count,
                box_edge: s.size.width,
                dt: s.dt,
                threads: rayon::current_num_threads(),
                batch: args.batch,
                warmup: args.warmup,
                steps: args.steps,
                device_ms,
                activation_ms,
                timed_start_unix_us,
                timed_end_unix_us,
                elapsed_ms,
                steps_per_second: rate,
                initial,
                final_state,
                batches,
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    #[test]
    fn engine_bench_is_opt_in_and_bounded() {
        let Some(Command::EngineBench(args)) = Cli::try_parse_from(["app", "engine-bench"])
            .unwrap()
            .command
        else {
            panic!()
        };
        assert_eq!(
            (args.engine, args.side, args.batch),
            (EngineChoice::Native, 6, 4)
        );
        for invalid in [
            ["--batch", "0"],
            ["--side", "21"],
            ["--side", "4"],
            ["--steps", "0"],
            ["--warmup", "100001"],
        ] {
            assert!(Cli::try_parse_from(["app", "engine-bench", invalid[0], invalid[1]]).is_err());
        }
        assert!(Cli::try_parse_from(["app", "engine-bench", "--coordinates"]).is_err());
    }

    #[test]
    fn scaled_examples_keep_lattice_density_and_supported_limits() {
        for edge in [5, 6, 10, 16, 20] {
            let cfg = demo(edge).unwrap();
            let s = &cfg.simulation;
            assert!(s.initial_lattice);
            assert_eq!(s.count, edge.pow(3));
            assert!((s.size.width / edge as f32 - 7.6 / 6.).abs() < 1e-6);
            for engine in EngineChoice::ALL {
                assert_eq!(
                    engine.check(&cfg, s.count).is_ok(),
                    engine != EngineChoice::Direct || edge <= 16
                );
            }
        }
    }

    #[test]
    #[ignore = "manual Studio scheduling measurement with HIVE_ENGINE_TEST_PYTHON"]
    fn measure_external_ui_wait() {
        let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
            eprintln!("Set HIVE_ENGINE_TEST_PYTHON to measure external stepping");
            return;
        };
        let cfg = demo(16).unwrap();
        let mut end = None;
        for interactive in [false, true, true, false] {
            let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
            live.select(EngineChoice::Openmm, Some(std::path::Path::new(&path)))
                .unwrap();
            live.step(4).unwrap();
            let mut times = vec![];
            let mut completed = 0;
            let begin = Instant::now();
            while completed < 24 {
                let t = Instant::now();
                let done = if interactive {
                    live.interactive_external(1)
                } else {
                    live.step(1).unwrap();
                    1
                };
                times.push(milliseconds(t));
                assert!(live.failure.is_none(), "{:?}", live.failure);
                assert!(
                    begin.elapsed().as_secs() < 120,
                    "provider did not make progress"
                );
                completed += done;
                if done == 0 {
                    // Model an event loop that returns to the provider every 8 ms.
                    std::thread::sleep(std::time::Duration::from_millis(8));
                }
            }
            let elapsed = milliseconds(begin);
            let final_state = endpoint(&live.gpu.engine_state().unwrap(), false).unwrap();
            assert_eq!(final_state.step, 28);
            assert_eq!(
                end.get_or_insert_with(|| final_state.phase_sha256.clone()),
                &final_state.phase_sha256
            );
            times.sort_by(f64::total_cmp);
            println!("interactive={interactive} calls={} wall_ms={elapsed:.3} busy_ms={:.3} p95_ms={:.3} max_ms={:.3}",times.len(),times.iter().sum::<f64>(),times[(times.len()*95).div_ceil(100)-1],times.last().unwrap());
        }
    }

    #[test]
    fn partial_final_batches_include_only_completed_steps_and_preserve_reports() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("engine.json");
        let mut args = Args {
            engine: EngineChoice::Direct,
            side: 17,
            seed: 42,
            warmup: 2,
            steps: 9,
            batch: 4,
            python: None,
            coordinates: true,
            out_json: Some(path.clone()),
        };
        assert!(run(args.clone()).is_err());
        assert!(!path.exists());
        args.side = 6;
        if GpuSimulation::new_headless(&demo(6).unwrap(), 42).is_err() {
            return;
        }
        for engine in [
            EngineChoice::Native,
            EngineChoice::Auto,
            EngineChoice::Cpu,
            EngineChoice::Sparse,
            EngineChoice::Direct,
        ] {
            args.engine = engine;
            let dest = dir.path().join(format!("{engine:?}.json"));
            args.out_json = Some(dest.clone());
            run(args.clone()).unwrap();
            let bytes = std::fs::read(&dest).unwrap();
            let d: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(d["initial"]["step"], 0);
            assert_eq!(d["final"]["step"], 11);
            assert_eq!(d["batches"][2]["steps"], 1);
            assert_eq!(d["batches"][0]["step"], 6);
            assert_eq!(d["final"]["particles"].as_array().unwrap().len(), 216);
            assert!(d["steps_per_second"].as_f64().unwrap() > 0.);
            assert!(run(args.clone()).is_err());
            assert_eq!(std::fs::read(dest).unwrap(), bytes);
        }
    }
}
