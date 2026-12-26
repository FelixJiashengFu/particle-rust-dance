use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use hive_core::force_check::{check, Comparison, Outcome, Report, Settings, DEFAULT_BULK_LIMIT};
use hive_core::{ensure_valid_config, RuntimeOverrides};

use super::{start::load_start_frame, SimBackend};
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

fn publish(path: &Path, result: &serde_json::Value) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut file, result)?;
    writeln!(file)?;
    file.as_file().sync_all()?;
    file.persist_noclobber(path)
        .with_context(|| format!("cannot publish a new report at {}", path.display()))?;
    Ok(())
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
    sim.step(args.steps);
    let (snapshot, stats) = sim.snapshot_with_stats()?;
    let tensor = if args.bulk || snapshot.len() <= DEFAULT_BULK_LIMIT {
        Some(sim.pressure_tensor()?)
    } else {
        None
    };
    let report = check(sim.config(), &snapshot, &stats, tensor, settings)?;
    println!(
        "{} | {} | {}",
        cfg.name,
        sim.backend_label(),
        sim.hardware()
    );
    print_report(&report);
    if let Some(path) = &args.out_json {
        let result = serde_json::json!({
            "schema": "particle-dance.force-check.v1",
            "version": env!("CARGO_PKG_VERSION"),
            "system": cfg.name, "seed": args.seed,
            "backend": sim.backend_label(), "hardware": sim.hardware(),
            "box": snapshot.box_size, "steps_advanced": args.steps,
            "start": start.map(|s| s.provenance),
            "report": report,
        });
        publish(path, &result)?;
    }
    ensure!(
        !args.strict || report.outcome == Outcome::Pass,
        "force check did not pass ({:?})",
        report.outcome
    );
    Ok(())
}
