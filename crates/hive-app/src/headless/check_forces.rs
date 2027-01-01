use anyhow::{ensure, Result};
use hive_core::force_check::{
    check, check_f64, Comparison, Outcome, Report, Settings, TrajectoryMonitor, DEFAULT_BULK_LIMIT,
};
use hive_core::{ensure_valid_config, GpuStatsOut, ParticleSnapshot, RuntimeOverrides};

use super::{json_report, start::load_start_frame, SimBackend};
use crate::cli::CheckForcesArgs;

fn print_comparison(label: &str, c: &Comparison) {
    println!(
        "{label:<16} {:>3} {:>14.6e} {:>14.6e} {:>11.3e} {:>11.3e}  {:?}",
        c.component, c.engine, c.reference, c.absolute_error, c.uncertainty, c.outcome
    );
}

fn print_report(report: &Report) {
    println!(
        "Step {} | {} of {} particles | {}D | {:?}",
        report.step,
        report.atoms.len(),
        report.count,
        report.dimensions,
        report.outcome
    );
    println!("Observable       dir         engine      reference   abs error    FD error  result");
    for atom in &report.atoms {
        let label = format!("{} #{}", atom.species, atom.id);
        for c in &atom.force {
            print_comparison(&label, c);
        }
    }
    if let Some(bulk) = &report.bulk {
        print_comparison("Energy", &bulk.energy);
        print_comparison("Virial", &bulk.virial);
        for c in &bulk.pressure {
            print_comparison("Pressure", c);
        }
    }
    println!(
        "Force error | max {:.4e} | RMS {:.4e} | sum of forces [{:.5e}, {:.5e}, {:.5e}]",
        report.max_force_error,
        report.rms_force_error,
        report.net_force[0],
        report.net_force[1],
        report.net_force[2]
    );
    for note in &report.notes {
        println!("  {note}");
    }
}

fn print_monitor(m: &TrajectoryMonitor) {
    println!(
        "Monitored {} frames | peak |dE|/N {:.6e} at step {} | peak |dP|/N {:.6e} at step {}",
        m.samples,
        m.max_energy_change_per_particle,
        m.max_energy_change_step,
        m.max_momentum_change_per_particle,
        m.max_momentum_change_step
    );
    println!(
        "Frames near caps {} | peak particle counts {} force, {} speed",
        m.near_cap_frames, m.peak_near_force_cap, m.peak_near_velocity_cap
    );
    if let (Some(change), Some(step)) = (
        m.max_conserved_change_per_particle,
        m.max_conserved_change_step,
    ) {
        println!("Conserved energy | peak |dH|/N {change:.6e} at step {step}");
    }
    if let Some(step) = m.first_near_cap_step {
        println!("First observed near a cap at step {step}");
    }
}

/// The default path still has only one readback. A monitored run reuses
/// its final readback for the independent derivative check.
fn advance(
    sim: &mut SimBackend<'_>,
    steps: u32,
    every: Option<std::num::NonZeroU32>,
) -> Result<(ParticleSnapshot, GpuStatsOut, Option<TrajectoryMonitor>)> {
    let Some(every) = every else {
        sim.step(steps);
        let (snapshot, stats) = sim.snapshot_with_stats()?;
        return Ok((snapshot, stats, None));
    };
    let mut left = steps;
    let mut monitor: Option<TrajectoryMonitor> = None;
    loop {
        let (snapshot, stats) = sim.snapshot_with_stats()?;
        let exchanged = sim.exchanged_energy()?;
        let totals = sim.precision_totals();
        match &mut monitor {
            None => {
                monitor = Some(TrajectoryMonitor::with_totals(
                    sim.config(),
                    &snapshot,
                    exchanged,
                    totals,
                )?)
            }
            Some(m) => m.observe_totals(sim.config(), &snapshot, exchanged, totals)?,
        }
        if left == 0 {
            return Ok((snapshot, stats, monitor));
        }
        let batch = left.min(every.get());
        sim.step(batch);
        left -= batch;
    }
}

pub fn cmd_check_forces(args: CheckForcesArgs) -> Result<()> {
    let settings = Settings {
        sample: args.sample,
        ids: args.ids,
        displacement: args.displacement,
        absolute: args.atol,
        relative: args.rtol,
    };
    settings.validate()?;
    if let Some(limit) = args.max_energy_change_per_particle {
        ensure!(
            limit.is_finite() && limit >= 0.0 && args.steps > 0,
            "the energy bound needs a finite nonnegative limit and at least one step"
        );
    }
    let loaded = args
        .source
        .require_and_load("check-forces", "10_benchmark_100k")?;
    let mut cfg = loaded.config;
    if let Some(path) = &args.out_json {
        ensure!(
            !path.try_exists()?,
            "report exists at {}. Choose a new file",
            path.display()
        );
    }
    let start = args
        .start_from
        .as_ref()
        .map(|path| load_start_frame(path, args.start_frame, &mut cfg, args.seed))
        .transpose()?;
    ensure_valid_config(&cfg)?;
    let overrides = RuntimeOverrides::default();
    let mut sim = if let Some(frame) = &start {
        SimBackend::try_from_frame(&cfg, args.backend, args.seed, &frame.snapshot, &overrides)?
    } else {
        SimBackend::try_new(&cfg, args.backend, args.seed, &overrides)?
    };
    let (snapshot, stats, monitor) = advance(&mut sim, args.steps, args.monitor_every)?;
    let tensor = if args.bulk || snapshot.len() <= DEFAULT_BULK_LIMIT {
        Some(sim.pressure_tensor()?)
    } else {
        None
    };
    let report = if let Some(cpu) = sim.precise_cpu() {
        check_f64(cpu, &snapshot, tensor, settings)?
    } else {
        check(sim.config(), &snapshot, &stats, tensor, settings)?
    };
    println!(
        "{} | {} | {}",
        cfg.name,
        sim.backend_label(),
        sim.hardware()
    );
    print_report(&report);
    let mut failures = Vec::new();
    if args.strict && report.outcome != Outcome::Pass {
        failures.push(format!("force check did not pass ({:?})", report.outcome));
    }
    if let Some(m) = &monitor {
        print_monitor(m);
        if let Some(step) = m.first_near_cap_step.filter(|_| args.reject_caps) {
            failures.push(format!("force or speed near a cap at step {step}"));
        }
        let (change, step) = m.largest_energy_error();
        if let Some(limit) = args
            .max_energy_change_per_particle
            .filter(|&limit| change > limit)
        {
            failures.push(format!(
                "energy change per particle exceeded {limit} at step {step}"
            ));
        }
    }
    if let Some(path) = &args.out_json {
        let mut result = serde_json::json!({
            "schema": "particle-dance.force-check.v1",
            "version": env!("CARGO_PKG_VERSION"),
            "system": cfg.name, "seed": args.seed,
            "backend": sim.backend_label(), "hardware": sim.hardware(),
            "box": snapshot.box_size, "steps_advanced": args.steps,
            "start": start.map(|s| s.provenance),
            "report": report,
        });
        if let Some(totals) = sim.precision_totals() {
            result["totals_f64"] = serde_json::to_value(totals)?;
        }
        if let Some(m) = &monitor {
            result["monitor"] = serde_json::json!({
                "every": args.monitor_every,
                "reject_caps": args.reject_caps,
                "energy_limit_per_particle": args.max_energy_change_per_particle,
                "summary": m,
            });
        }
        result["failures"] = serde_json::json!(failures);
        json_report::publish(path, &result)?;
    }
    ensure!(failures.is_empty(), "{}", failures.join(", "));
    Ok(())
}
