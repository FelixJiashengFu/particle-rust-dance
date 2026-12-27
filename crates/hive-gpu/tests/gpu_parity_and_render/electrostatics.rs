//! The `electrostatics` block on the GPU against the CPU and against independent energies.

use hive_core::force_check::{check, Outcome, Settings};
use hive_core::{
    parse_yaml_config, BarostatMode, CpuSimulation, EngineState, IntegratorMode, ParticleSnapshot,
    RuntimeOverrides, SimulationConfig, ThermostatMode, ValidatedConfig,
};
use hive_gpu::GpuSimulation;

use crate::common::{assert_snapshots_match, compare_gpu_vs_cpu_parity};

const SALT: &str = include_str!("../../../../tools/examples/molten-salt.yml");
const PLANE: &str = include_str!("../../../../tools/examples/planar-ions.yml");

const METHODS: [&str; 4] = [
    "{ method: ewald, constant: 5, cutoff: 2.4, tolerance: 1.0e-5 }",
    "{ method: reactionField, constant: 5, cutoff: 2.4 }",
    "{ method: reactionField, constant: 5, cutoff: 2.4, dielectric: 20 }",
    "{ method: dampedShiftedForce, constant: 5, cutoff: 2.4 }",
];

/// Three species with a net charge, one of them neutral, without Newtonian dynamics on a lattice.
fn ions(electrostatics: &str, three: bool, interactions: &str) -> String {
    let (count, edge) = if three { (216, 7.3) } else { (144, 13.2) };
    format!(
        "simulation:
  count: {count}
  dT: 0.001
  boundary: Periodic
  threeDimensions: {three}
  size: {{ width: {edge}, height: {edge}, depth: {edge} }}
  minGridSize: 2.4
  initTemperature: 1
  initialLattice: true
  cutoffR: 1.9
  cutoffD: 0.3
  integrator: VelocityVerlet
electrostatics: {electrostatics}
particles:
  Cation: {{ mass: 1, charge: 2, distribution: 1 }}
  Anion: {{ mass: 2.5, charge: -1, distribution: 1.7 }}
  Atom: {{ mass: 1.5, distribution: 0.3 }}
{interactions}"
    )
}

const CORES: &str = "interactions:
  wca:
    Cation-Cation: { sigma: 1, epsilon: 1 }
    Cation-Anion: { sigma: 1, epsilon: 1 }
    Anion-Anion: { sigma: 1, epsilon: 1 }
    Atom-Atom: { sigma: 1, epsilon: 1 }
    Atom-Anion: { sigma: 1, epsilon: 1 }
    Atom-Cation: { sigma: 1, epsilon: 1 }
";

/// Three-body terms seed the same buffer as the reciprocal part, and Tersoff pairs are directed.
const ANGULAR: &str = "interactions:
  stillinger_weber:
    Atom-Atom-Atom: { epsilon: 1, sigma: 1.1, a: 1.8, lambda: 21, gamma: 1.2, A: 7.049556, B: 0.6022246, p: 4, q: 0 }
    Anion-Anion-Anion: { epsilon: 1, sigma: 1.1, a: 1.8, lambda: 21, gamma: 1.2, A: 7.049556, B: 0.6022246, p: 4, q: 0 }
  wca:
    Cation-Cation: { sigma: 1, epsilon: 1 }
    Cation-Anion: { sigma: 1, epsilon: 1 }
";
const COORDINATED: &str = "interactions:
  tersoff_conservative:
    Anion-Anion: { A: 40, B: 12, lambda1: 2.8, lambda2: 1.3, beta: 0.65, n: 2 }
  wca:
    Cation-Cation: { sigma: 1, epsilon: 1 }
    Cation-Anion: { sigma: 1, epsilon: 1 }
";

fn valid(yaml: &str) -> SimulationConfig {
    let config = parse_yaml_config(yaml).expect("yaml");
    ValidatedConfig::try_new(config)
        .expect("valid configuration")
        .into_inner()
}

#[test]
fn both_engines_agree_for_every_method_and_dimension() {
    for three in [true, false] {
        for method in METHODS {
            compare_gpu_vs_cpu_parity(&ions(method, three, CORES), 25, 3, 5e-3, 5e-3);
        }
        // Charges without any other rule.
        compare_gpu_vs_cpu_parity(&ions(METHODS[0], three, ""), 5, 3, 5e-3, 5e-3);
        compare_gpu_vs_cpu_parity(&ions(METHODS[0], three, ANGULAR), 10, 3, 5e-3, 5e-3);
        compare_gpu_vs_cpu_parity(&ions(METHODS[0], three, COORDINATED), 10, 3, 5e-3, 5e-3);
    }
}

#[test]
fn gpu_forces_energy_and_tensor_agree_with_a_reference_sum() {
    for three in [true, false] {
        for (method, rules) in [(0, CORES), (0, ANGULAR), (0, ""), (1, CORES), (3, CORES)] {
            let cfg = valid(&ions(METHODS[method], three, rules));
            let mut gpu = GpuSimulation::new_headless(&cfg, 4).expect("GPU");
            gpu.step(7);
            let frame = gpu.readback_snapshot().expect("frame");
            let stats = gpu.readback_stats().expect("stats");
            let tensor = gpu.pressure_tensor().expect("tensor");
            let settings = Settings {
                sample: 6,
                relative: 1e-3,
                absolute: 2e-3,
                ..Default::default()
            };
            let report = check(gpu.config(), &frame, &stats, Some(tensor), settings);
            let report = report.expect("check");
            assert_eq!(
                report.outcome,
                Outcome::Pass,
                "{} 3D={three}: {report:#?}",
                METHODS[method]
            );
        }
    }
}

/// Recorded tensors use the structure factors of their own step.
#[test]
fn a_recorded_pressure_series_equals_single_tensors() {
    for three in [true, false] {
        let cfg = valid(&ions(METHODS[0], three, CORES));
        let mut recorded = GpuSimulation::new_headless(&cfg, 4).expect("GPU");
        let mut stopping = GpuSimulation::new_headless(&cfg, 4).expect("GPU");
        let mut cpu = CpuSimulation::new(&cfg, 4);
        let mut series = Vec::new();
        recorded
            .step_recording_stress(12, 3, &mut series)
            .expect("series");
        assert_eq!(series.len(), 4);
        for tensor in series {
            stopping.step(3);
            cpu.step(3);
            assert_eq!(tensor, stopping.pressure_tensor().expect("tensor"));
            for (a, b) in tensor.0.iter().zip(cpu.pressure_tensor().0) {
                assert!((a - b).abs() < 2e-3, "{tensor:?}");
            }
        }
    }
}

#[test]
fn an_ionic_run_repeats_and_resumes_bit_for_bit() {
    let mut cfg = valid(PLANE);
    for (name, npt) in [("planar", false), ("constant pressure", true)] {
        if npt {
            cfg = valid(SALT);
            cfg.simulation.barostat = BarostatMode::CellRescale;
            cfg.simulation.barostat_every = 3;
            cfg.simulation.target_pressure = 5.0;
            // The box can shrink before the cutoff reaches half of it.
            cfg.electrostatics.as_mut().expect("block").cutoff = 2.6;
        }
        let state = |sim: &GpuSimulation| sim.engine_state().expect("state").to_bytes();
        let mut whole = GpuSimulation::new_headless(&cfg, 6).expect("GPU");
        whole.step(40);
        let mut parts = GpuSimulation::new_headless(&cfg, 6).expect("GPU");
        parts.step(17);
        let saved = EngineState::from_bytes(&state(&parts)).expect("state");
        // A used engine must not keep the wave vectors of its former box.
        whole.reload_config(&cfg, 6).expect("reload");
        whole.restore_engine_state(&saved).expect("restore");
        whole.step(23);
        parts.step(23);
        assert!(state(&whole) == state(&parts), "{name}");
        if npt {
            let counts = parts.barostat_counts();
            assert!(counts.accepted > 2, "{counts:?}");
            assert_ne!(parts.config().simulation.size, cfg.simulation.size);
        }
    }
}

fn fresh(gpu: &GpuSimulation, frame: &ParticleSnapshot) -> ParticleSnapshot {
    CpuSimulation::from_snapshot(gpu.config(), frame, 1)
        .expect("engine")
        .snapshot()
}

fn assert_current(gpu: &mut GpuSimulation, label: &str) {
    let frame = gpu.readback_snapshot().expect("frame");
    let expected = fresh(gpu, &frame);
    let total = |frame: &ParticleSnapshot| -> f64 {
        let energies = frame.potential_energies.iter();
        energies.map(|&e| f64::from(e)).sum()
    };
    let n = frame.len() as f64;
    let error = (total(&frame) - total(&expected)).abs() / n;
    assert!(error < 2e-4, "{label}: energy off by {error} per ion");
    let mut sorted = expected.orig_ids.iter().enumerate().collect::<Vec<_>>();
    sorted.sort_by_key(|&(_, id)| *id);
    for (i, &id) in frame.orig_ids.iter().enumerate() {
        let other = expected.forces[sorted[id as usize].0];
        for (a, b) in frame.forces[i].iter().zip(other) {
            assert!((a - b).abs() < 5e-3 + 1e-3 * b.abs(), "{label}: {a} {b}");
        }
    }
}

#[test]
fn overrides_and_reactions_reach_the_reciprocal_part() {
    let mut cfg = valid(&ions(METHODS[0], true, CORES));
    let mut gpu = GpuSimulation::new_headless(&cfg, 2).expect("GPU");
    gpu.step(5);
    for (path, value) in [
        ("particles.Cation.charge", 1.0),
        ("electrostatics.constant", 9.0),
        ("electrostatics.alpha", 1.6),
    ] {
        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert(path.into(), value);
        gpu.update_overrides(&overrides).expect("valid override");
        assert_current(&mut gpu, path);
    }

    let rule = "simulation: { count: 1 }
particles: { Cation: {}, Anion: {}, Atom: {} }
reactions:
  - { reactants: [Cation, Anion], products: [Atom, Atom], cutoff: 1.5, probability: 0.3 }";
    cfg.reactions = parse_yaml_config(rule).expect("rule").reactions;
    cfg.simulation.conversion_rate = 4;
    let mut gpu = GpuSimulation::new_headless(&cfg, 2).expect("GPU");
    let atoms = |frame: &ParticleSnapshot| frame.types.iter().filter(|&&t| t == 2).count();
    let before = atoms(&gpu.readback_snapshot().expect("frame"));
    gpu.step(4);
    let after = atoms(&gpu.readback_snapshot().expect("frame"));
    assert!(after > before, "{after} atoms");
    assert_current(&mut gpu, "after a reaction");
    // Steps without a reaction in between leave the seeds of the force pass alone.
    gpu.step(3);
    assert_current(&mut gpu, "after further steps");
}

#[test]
fn one_engine_can_switch_electrostatics_on_and_off() {
    let plain = valid(
        &ions(METHODS[0], true, CORES)
            .lines()
            .filter(|line| !line.starts_with("electrostatics"))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let mut reused = GpuSimulation::new_headless(&plain, 5).expect("GPU");
    for method in [0, 3, 1] {
        for cfg in [valid(&ions(METHODS[method], true, CORES)), plain.clone()] {
            reused.reload_config(&cfg, 5).expect("reload");
            reused.step(6);
            let mut new = GpuSimulation::new_headless(&cfg, 5).expect("GPU");
            new.step(6);
            assert_snapshots_match(
                &reused.readback_snapshot().expect("frame"),
                &new.readback_snapshot().expect("frame"),
                METHODS[method],
            );
        }
    }
}

#[test]
fn a_melt_conserves_its_energy_on_the_gpu() {
    let mut cfg = valid(SALT);
    cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    cfg.simulation.thermostat = ThermostatMode::None;
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).expect("GPU");
    gpu.step(100);
    let mut total = || {
        let stats = gpu.readback_stats().expect("stats");
        gpu.step(100);
        f64::from(stats.sum_ke) + f64::from(stats.sum_pe)
    };
    let start = total();
    let n = f64::from(cfg.simulation.count);
    for _ in 0..5 {
        let drift = (total() - start).abs() / n;
        assert!(drift < 5e-3, "{drift} kT per ion");
    }
}

/// Sums along the shortest axis could cancel to a small part of their terms.
#[test]
fn all_axes_of_a_long_box_are_equally_exact() {
    let mut tested = 0;
    for (size, count) in [([60.0f32, 8.0, 7.0], 300u32), ([30.0, 30.0, 7.0], 560)] {
        let mut cfg = valid(SALT);
        let s = &mut cfg.simulation;
        s.count = count;
        s.size = size.into();
        s.initial_cell = None;
        s.initial_core_scale = Some(0.9);
        let tolerance = 1e-4;
        let e = cfg.electrostatics.as_mut().expect("a block");
        e.tolerance = tolerance;
        let constant = f64::from(e.constant);
        let cfg = ValidatedConfig::try_new(cfg).expect("valid").into_inner();
        let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 42) else {
            continue;
        };
        sim.step(20);
        let frame = sim.readback_snapshot().expect("frame");
        let stats = sim.readback_stats().expect("stats");
        let settings = Settings {
            sample: 12,
            ..Settings::default()
        };
        let report = check(sim.config(), &frame, &stats, None, settings).expect("check");
        // What the tolerance admits along one axis
        let density = f64::from(count) / size.iter().map(|x| f64::from(*x)).product::<f64>();
        let admitted = constant * f64::from(tolerance) * density.powf(2.0 / 3.0) / 3f64.sqrt();
        for axis in 0..3 {
            let squares = report
                .atoms
                .iter()
                .map(|a| a.force[axis].absolute_error.powi(2));
            let rms = (squares.sum::<f64>() / report.atoms.len() as f64).sqrt();
            assert!(
                rms < 2.0 * admitted,
                "{size:?}, axis {axis}: {rms} {admitted}"
            );
        }
        tested += 1;
    }
    println!("{tested} boxes");
}

/// A new Ewald sum for the grown box would be refused, but the run goes on with the one it has.
#[test]
fn a_growing_box_keeps_its_barostat() {
    let mut cfg = valid(SALT);
    let s = &mut cfg.simulation;
    s.count = 64;
    s.size = [10.0, 10.0, 10.0].into();
    s.initial_cell.as_mut().expect("rock salt").repeat = [2, 2, 2];
    s.dt = 0.002;
    s.integrator = IntegratorMode::Langevin;
    s.min_grid_size = 3.0;
    s.barostat = BarostatMode::CellRescale;
    s.target_pressure = 0.01;
    s.barostat_tau = 0.02;
    s.compressibility = 1.0;
    s.barostat_every = 2;
    let e = cfg.electrostatics.as_mut().expect("a block");
    e.constant = 1.0;
    e.cutoff = 1.23;
    e.tolerance = 1e-7;
    let cfg = ValidatedConfig::try_new(cfg).expect("valid").into_inner();
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 5) else {
        return;
    };
    sim.step(80);
    let grown = sim.config();
    assert!(
        grown.try_to_gpu_pair_table().is_err(),
        "{:?}",
        grown.simulation.size
    );
    assert_eq!(sim.barostat_counts().attempted, 40);
}
