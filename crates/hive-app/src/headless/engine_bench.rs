//! A common Studio workload, including frame delivery and a completion fence.
//! Each invocation creates one engine. No window, playback or analytics jobs are run.
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use hive_core::{EngineState, GpuStatsOut, SimulationConfig};
use hive_gpu::GpuSimulation;
use serde::Serialize;

use crate::studio::engines::{EngineChoice, Live, DEMO};
use crate::study_bundle::sha256_hex;

#[derive(Debug, clap::Args)]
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
}

fn milliseconds(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn run_batch(live: &mut Live, steps: u32) -> Result<Batch> {
    let before = live.gpu.step_count();
    let start = Instant::now();
    live.step(steps)?;
    let submit_ms = milliseconds(start);
    // All providers commit to the same GPU buffers. Block for those writes as well
    // as any asynchronous integration kernels before stopping the clock.
    let GpuStatsOut { sum_ke, sum_pe, .. } = live.gpu.readback_stats()?;
    let elapsed_ms = milliseconds(start);
    let step = live.gpu.step_count();
    let energy = f64::from(sum_ke) + f64::from(sum_pe);
    ensure!(
        step == before + u64::from(steps) && energy.is_finite(),
        "Invalid benchmark frame"
    );
    Ok(Batch {
        step,
        steps,
        submit_ms,
        elapsed_ms,
        energy,
    })
}

pub fn run(args: Args) -> Result<()> {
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
        .or_else(|| std::env::var_os("PARTICLE_DANCE_PYTHON").map(PathBuf::from));
    if args.engine.external() {
        ensure!(
            python
                .as_deref()
                .is_some_and(|p| p.is_absolute() && p.is_file()),
            "Select a trusted Python interpreter with --python"
        );
    }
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
    let mut batches = Vec::with_capacity(args.steps.div_ceil(args.batch) as usize);
    while remaining > 0 {
        let steps = remaining.min(args.batch);
        batches.push(run_batch(&mut live, steps)?);
        remaining -= steps;
    }
    let elapsed_ms = batches.iter().map(|b| b.elapsed_ms).sum::<f64>();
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
        batches.len(),
        elapsed_ms,
        rate,
        live.provider()
    );
    if let Some(path) = args.out_json {
        super::json_report::publish(
            &path,
            &serde_json::json!({
                "schema":"particle-dance.engine-bench.v1", "version":env!("CARGO_PKG_VERSION"),
                "engine":engine.get_name(),"provider":live.provider(),"adapter":live.gpu.adapter_name(),
                "seed":args.seed,"side":args.side,"count":s.count,"box_edge":s.size.width,"dt":s.dt,
                "threads":rayon::current_num_threads(),"batch":args.batch,"warmup":args.warmup,"steps":args.steps,
                "device_ms":device_ms,"activation_ms":activation_ms,"elapsed_ms":elapsed_ms,"steps_per_second":rate,
                "initial":initial,"final":final_state,"batches":batches
            }),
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
}
