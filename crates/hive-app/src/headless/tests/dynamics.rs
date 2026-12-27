//! What a run reports about velocity rescaling and about a FIRE minimization.

use serde_json::Value;

use super::cpu_run_args;
use crate::cli::BackendChoice;
use crate::headless::cmd_run;
use crate::headless::start::drift_warning;

const FLUID: &str = r"
name: Fluid
simulation:
  count: 125
  initialLattice: true
  initTemperature: 1.5
  threeDimensions: true
  boundary: periodic
  size: { width: 5.6, height: 5.6, depth: 5.6 }
  minGridSize: 2.5
  dT: 0.004
  integrator: velocityVerlet
  thermostat: velocityRescale
  thermostatTau: 0.1
  targetVelocity: 3.0
particles:
  A: { mass: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
";

/// Runs `yaml` and returns its summary and the first line of its thermodynamic series.
fn run(yaml: &str, steps: u64, backend: BackendChoice) -> (Value, String) {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("in.yml"), yaml).unwrap();
    let mut args = cpu_run_args(path("in.yml"), steps, path("run.json"));
    args.backend = backend;
    args.out_csv = Some(path("thermo.csv"));
    args.analysis.thermo_every = Some(10);
    cmd_run(args).unwrap();
    let json = std::fs::read_to_string(path("run.json")).unwrap();
    let csv = std::fs::read_to_string(path("thermo.csv")).unwrap();
    let header = csv.lines().find(|line| line.starts_with("step"));
    (
        serde_json::from_str(&json).unwrap(),
        header.unwrap().to_string(),
    )
}

fn backends() -> Vec<BackendChoice> {
    let gpu = hive_gpu::GpuSimulation::new_headless(&Default::default(), 1).is_ok();
    if !gpu {
        eprintln!("Without the GPU: no adapter");
    }
    let mut all = vec![BackendChoice::Cpu];
    all.extend(gpu.then_some(BackendChoice::Gpu));
    all
}

#[test]
fn the_summary_holds_the_conserved_energy_of_a_canonical_run() {
    for backend in backends() {
        let (json, header) = run(FLUID, 300, backend);
        assert!(header.ends_with(",A_count,conserved_energy"), "{header}");
        assert_eq!(json["thermostat"], "VelocityRescale");
        assert_eq!(json["caveats"]["canonical_fluctuations"], true);
        let energy = &json["thermodynamics"]["conserved_energy"];
        assert_eq!(energy["degrees_of_freedom"], 372.0);
        let number = |key: &str| energy[key].as_f64().unwrap();
        assert!(number("exchanged").abs() > 5.0, "{energy}");
        assert!(number("largest_change_per_particle") < 5e-3, "{energy}");
        assert!(number("largest_change_per_particle") > 0.0);
        assert!(json.get("minimization").is_none());
    }
}

#[test]
fn other_runs_keep_their_columns_and_summaries() {
    let (json, header) = run(
        &FLUID.replace("velocityRescale", "none"),
        20,
        BackendChoice::Cpu,
    );
    assert!(header.ends_with(",A_count"), "{header}");
    assert!(json["thermodynamics"].get("conserved_energy").is_none());
    assert!(json.get("minimization").is_none());
}

#[test]
fn the_summary_tells_how_a_minimization_ended() {
    let search = FLUID
        .replace("velocityVerlet", "fire\n  forceTolerance: 0.05")
        .replace("initialLattice: true", "initialCoreScale: 0.8")
        .replace("count: 125", "count: 100");
    for backend in backends() {
        let (json, _) = run(&search, 2, backend);
        let end = &json["minimization"];
        assert_eq!(
            (&end["converged"], &end["stuck"]),
            (&false.into(), &false.into())
        );
        assert_eq!(end["force_evaluations"], 3);
        let (json, header) = run(&search, 4000, backend);
        assert!(!header.contains("conserved"));
        let end = &json["minimization"];
        assert_eq!(end["converged"], true, "{end}");
        assert!(end["max_force"].as_f64().unwrap() <= 0.05);
        assert!(end["force_evaluations"].as_u64().unwrap() < 4000);
        assert_eq!(json["thermodynamics"]["kinetic_energy"], 0.0);
        assert_eq!(json["caveats"]["canonical_fluctuations"], false);
    }
}

#[test]
fn a_frame_that_drifts_as_a_whole_is_reported() {
    let cfg = |yaml: &str| hive_core::parse_yaml_config(yaml).unwrap();
    let still = hive_core::CpuSimulation::new(&cfg(FLUID), 3).snapshot();
    let warning = |frame: &_, yaml: &str| drift_warning(frame, &cfg(yaml));
    assert_eq!(warning(&still, FLUID), None);
    let mut frame = still.clone();
    for velocity in &mut frame.velocities {
        velocity[0] += 1.0;
    }
    let text = warning(&frame, FLUID).unwrap();
    assert!(
        text.contains("removeDrift") && text.contains("62.5"),
        "{text}"
    );
    let removed = FLUID.replace("  dT:", "  removeDrift: 100\n  dT:");
    assert_eq!(warning(&frame, &removed), None);
    let other = FLUID.replace(
        "thermostat: velocityRescale\n  thermostatTau: 0.1",
        "thermostat: Berendsen",
    );
    assert_eq!(warning(&frame, &other), None);
    // An annealing schedule replaces the target, which can then have any value.
    for target in ["0.0", "300.0"] {
        let yaml = FLUID.replace("targetVelocity: 3.0", &format!("targetVelocity: {target}"));
        assert_eq!(warning(&still, &yaml), None);
        assert!(warning(&frame, &yaml).is_some());
    }
}

#[test]
fn a_velocity_out_of_the_plane_is_no_drift() {
    let flat = FLUID
        .replace("threeDimensions: true", "threeDimensions: false")
        .replace("count: 125", "count: 25");
    let cfg = hive_core::parse_yaml_config(&flat).unwrap();
    let mut frame = hive_core::CpuSimulation::new(&cfg, 3).snapshot();
    for velocity in &mut frame.velocities {
        velocity[2] = 5.0;
    }
    assert_eq!(drift_warning(&frame, &cfg), None);
    for velocity in &mut frame.velocities {
        velocity[1] += 5.0;
    }
    assert!(drift_warning(&frame, &cfg).is_some());
}
