//! The published numbers and the energy derivatives are checked in hive-core/tests/metals.
use hive_core::force_check::{check, Outcome, Settings};
use hive_core::{
    ensure_valid_config, parse_yaml_config, BarostatMode, BoundaryMode, ConversionDef,
    CpuSimulation, IntegratorMode, ParticleSnapshot, SimulationConfig,
};
use hive_gpu::GpuSimulation;

const LJ: &str = include_str!("../../../../tools/examples/lj-fluid.yml");

/// 500 atoms at random sites of an fcc lattice, in units of the copper parameters.
fn alloy(second: &str) -> SimulationConfig {
    let cfg = parse_yaml_config(&format!(
        "simulation:
  count: 500
  threeDimensions: true
  boundary: periodic
  size: {{ width: 5.0, height: 5.1, depth: 4.9 }}
  minGridSize: 1.6
  dT: 0.0005
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 8
  maxVelocity: 1000
  initialCell:
    repeat: [5, 5, 5]
    sites: [{{ at: [0, 0, 0] }}, {{ at: [0.5, 0.5, 0] }}, {{ at: [0.5, 0, 0.5] }}, {{ at: [0, 0.5, 0.5] }}]
particles:
  A: {{ mass: 1, radius: 0.35, distribution: 2 }}
  B: {{ mass: 1.7, radius: 0.35, distribution: 1 }}
interactions:
  suttonChen:
    A-A: {{ epsilon: 1, a: 1, n: 9, m: 6, c: 39.432, switchOn: 1.3, switchOff: 1.6 }}
    B-B: {{ {second}, switchOn: 1.2, switchOff: 1.5 }}
    A-B: {{}}
"
    ))
    .unwrap();
    ensure_valid_config(&cfg).unwrap();
    cfg
}

const NICKEL: &str = "epsilon: 1.2685, a: 0.975, n: 9, m: 6, c: 39.432";
/// Silver exponents, so that the mixed ones are 10.5 and 6, scaled to the energy of copper.
const SILVER: &str = "epsilon: 0.2, a: 1.05, n: 12, m: 6, c: 144.41";

fn mono() -> SimulationConfig {
    let mut cfg = alloy(NICKEL);
    cfg.particles.truncate(1);
    cfg.pairwise.truncate(1);
    cfg
}

/// A triangular layer with the distance between neighbors that has the lowest energy.
fn sheet() -> SimulationConfig {
    let mut cfg = mono();
    let s = &mut cfg.simulation;
    s.three_dimensions = false;
    s.size = [12.0 * 0.671, 7.0 * 0.671 * 3f32.sqrt(), 1.0].into();
    s.count = 168;
    let cell = s.initial_cell.as_mut().unwrap();
    cell.repeat = [12, 7, 1];
    cell.sites.truncate(2);
    ensure_valid_config(&cfg).unwrap();
    cfg
}

fn compare(cpu: &ParticleSnapshot, gpu: &ParticleSnapshot, tolerance: f32) {
    let mut net = [0.0f64; 3];
    let mut worst = 0.0f32;
    let mut place = vec![0; cpu.orig_ids.len()];
    for (j, id) in cpu.orig_ids.iter().enumerate() {
        place[*id as usize] = j;
    }
    for (i, id) in gpu.orig_ids.iter().enumerate() {
        let j = place[*id as usize];
        let (a, b) = (cpu.potential_energies[j], gpu.potential_energies[i]);
        assert!((a - b).abs() < 1e-6 * a.abs() + tolerance, "energy {a} {b}");
        for ((sum, x), y) in net.iter_mut().zip(gpu.forces[i]).zip(cpu.forces[j]) {
            *sum += f64::from(x);
            worst = worst.max((x - y).abs());
        }
    }
    assert!(worst < tolerance, "force error {worst}");
    // Walls push on the atoms from outside.
    let closed = cpu.boundary == BoundaryMode::Periodic;
    assert!(
        !closed || net.iter().all(|f| f.abs() < 1e-2),
        "net force {net:?}"
    );
}

fn compare_totals(cpu: &CpuSimulation, gpu: &mut GpuSimulation) {
    let (a, b) = (cpu.stats(), gpu.readback_stats().unwrap());
    assert!((a.sum_pe / b.sum_pe - 1.0).abs() < 1e-6);
    // The virial is the small difference of a repulsive and an attractive part near 1e6.
    assert!(
        (a.sum_virial - b.sum_virial).abs() < 2.0,
        "{} {}",
        a.sum_virial,
        b.sum_virial
    );
    let s = &cpu.config().simulation;
    let volume = s.size.volume_f64(s.three_dimensions);
    let (a, b) = (cpu.pressure_tensor().0, gpu.pressure_tensor().unwrap().0);
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() * volume < 2.0, "{a:?} and {b:?}");
    }
}

#[test]
fn metals_agree_with_the_cpu_in_every_geometry() {
    let mut gpu = GpuSimulation::new_headless(&mono(), 7).unwrap();
    for base in [mono(), alloy(NICKEL), alloy(SILVER), sheet()] {
        for boundary in [BoundaryMode::Periodic, BoundaryMode::SoftWall] {
            for compensated in [false, true] {
                let mut cfg = base.clone();
                cfg.simulation.boundary = boundary;
                cfg.simulation.compensated_drift = compensated;
                cfg.simulation.wall_sigma = 0.1;
                gpu.reload_config(&cfg, 7).unwrap();
                let mut cpu = CpuSimulation::new(&cfg, 7);
                compare(&cpu.snapshot(), &gpu.readback_snapshot().unwrap(), 1.5e-3);
                for steps in [1, 20] {
                    cpu.step(steps);
                    gpu.step(steps);
                    compare(&cpu.snapshot(), &gpu.readback_snapshot().unwrap(), 2e-2);
                    compare_totals(&cpu, &mut gpu);
                }
            }
        }
    }
}

#[test]
fn metals_agree_with_the_independent_energy() {
    for cfg in [mono(), alloy(SILVER)] {
        let mut gpu = GpuSimulation::new_headless(&cfg, 3).unwrap();
        gpu.step(15);
        let snap = gpu.readback_snapshot().unwrap();
        let (stats, stress) = (
            gpu.readback_stats().unwrap(),
            gpu.pressure_tensor().unwrap(),
        );
        let report = check(
            &cfg,
            &snap,
            &stats,
            Some(stress),
            Settings {
                absolute: 2e-3,
                relative: 1e-4,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(report.outcome, Outcome::Pass, "{report:#?}");
    }
}

fn energy(gpu: &GpuSimulation) -> f64 {
    let stats = gpu.readback_stats().unwrap();
    f64::from(stats.sum_pe) + f64::from(stats.sum_ke)
}

#[test]
fn a_metal_crystal_conserves_energy_and_repeats_after_a_checkpoint() {
    let cfg = alloy(NICKEL);
    let mut gpu = GpuSimulation::new_headless(&cfg, 11).unwrap();
    let start = energy(&gpu);
    let mut peak = 0.0f64;
    for _ in 0..40 {
        gpu.step(10);
        peak = peak.max((energy(&gpu) - start).abs());
    }
    // The kinetic energy starts at 6000.
    assert!(peak < 3.0, "energy error {peak}");
    let saved = gpu.engine_state().unwrap();
    let stress = gpu.pressure_tensor().unwrap();
    gpu.step(30);
    let expected = gpu.engine_state().unwrap().to_bytes();
    let mut resumed = GpuSimulation::new_headless(&cfg, 11).unwrap();
    resumed.restore_engine_state(&saved).unwrap();
    assert_eq!(resumed.pressure_tensor().unwrap(), stress);
    resumed.step(30);
    assert!(resumed.engine_state().unwrap().to_bytes() == expected);
}

#[test]
fn a_pressure_query_on_an_uploaded_frame_finds_the_densities_first() {
    let cfg = alloy(NICKEL);
    let mut cpu = CpuSimulation::new(&cfg, 5);
    cpu.step(10);
    let mut gpu = GpuSimulation::new_headless(&cfg, 5).unwrap();
    gpu.upload_snapshot(&cpu.snapshot()).unwrap();
    let (a, b) = (cpu.pressure_tensor().0, gpu.pressure_tensor().unwrap().0);
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 0.02, "{a:?} and {b:?}");
    }
    cpu.step(1);
    gpu.step(1);
    compare(&cpu.snapshot(), &gpu.readback_snapshot().unwrap(), 1e-2);
}

#[test]
fn a_conversion_refreshes_the_densities_of_the_neighbors() {
    let mut cfg = alloy(SILVER);
    cfg.simulation.conversion_rate = 1;
    cfg.particles[1].def.convert_to = Some(ConversionDef {
        target_type: "A".to_owned(),
        chance: 0.5,
    });
    let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();
    gpu.step(1);
    let snap = gpu.readback_snapshot().unwrap();
    assert!(snap.types.contains(&1));
    let fresh = CpuSimulation::from_snapshot(&cfg, &snap, 7).unwrap();
    compare(&fresh.snapshot(), &snap, 5e-3);
}

/// The barostat evaluates the forces outside of a step. Overrides and other models exchange the
/// pipelines.
#[test]
fn volume_moves_overrides_and_other_models_keep_the_metal_state() {
    let mut cfg = alloy(NICKEL);
    let s = &mut cfg.simulation;
    s.integrator = IntegratorMode::Langevin;
    s.target_velocity = 24.0;
    s.langevin_gamma = 5.0;
    s.size = [5.1; 3].into();
    s.barostat = BarostatMode::CellRescale;
    s.target_pressure = 50.0;
    s.barostat_tau = 0.05;
    s.compressibility = 1e-3;
    s.barostat_every = 5;
    ensure_valid_config(&cfg).unwrap();
    let run = |gpu: &mut GpuSimulation| {
        gpu.step(60);
        assert!(
            gpu.barostat_counts().accepted > 5,
            "{:?}",
            gpu.barostat_counts()
        );
        let snap = gpu.readback_snapshot().unwrap();
        let fresh = CpuSimulation::from_snapshot(&cfg, &snap, 7).unwrap();
        compare(&fresh.snapshot(), &snap, 5e-3);
        gpu.engine_state().unwrap().to_bytes()
    };
    let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();
    let first = run(&mut gpu);

    let fluid = parse_yaml_config(LJ).unwrap();
    gpu.reload_config(&fluid, 1).unwrap();
    gpu.step(20);
    let after_metal = gpu.engine_state().unwrap().to_bytes();
    let mut only_fluid = GpuSimulation::new_headless(&fluid, 1).unwrap();
    only_fluid.step(20);
    assert!(after_metal == only_fluid.engine_state().unwrap().to_bytes());

    gpu.reload_config(&cfg, 7).unwrap();
    assert!(run(&mut gpu) == first);

    let mut overrides = hive_core::RuntimeOverrides::default();
    overrides.set_param("interactions.suttonChen.B-B.c", 38.0);
    gpu.update_overrides(&overrides).unwrap();
    let mut changed = cfg.clone();
    changed.pairwise[1].params.insert("c".into(), 38.0);
    let snap = gpu.readback_snapshot().unwrap();
    let fresh = CpuSimulation::from_snapshot(&changed, &snap, 7).unwrap();
    compare(&fresh.snapshot(), &snap, 5e-3);
}

#[test]
fn metals_share_a_mixture_with_radial_and_angular_potentials() {
    let cfg = parse_yaml_config(
        "simulation:
  count: 60
  threeDimensions: true
  boundary: periodic
  size: { width: 6, height: 6, depth: 6 }
  minGridSize: 2.4
  dT: 0.0005
  initialCoreScale: 0.95
  initTemperature: 0.5
particles:
  M: { mass: 1, radius: 0.5 }
  S: { mass: 1, radius: 0.5 }
interactions:
  suttonChen:
    M-M: { epsilon: 0.02, a: 1.4, n: 9, m: 6, c: 39.432, switchOn: 1.8, switchOff: 2.4 }
  morse:
    M-M: { De: 0.3, a: 2, re: 1.2, switchOn: 1.8, switchOff: 2.4 }
  lennardJones:
    M-S: { sigma: 1, epsilon: 1, shiftedForceCutoff: 2.2 }
  stillinger_weber:
    S-S-S: { epsilon: 1, sigma: 1.0, a: 1.9, lambda: 21, gamma: 1.2, A: 7.05, B: 0.60, p: 4, q: 0 }
",
    )
    .unwrap();
    ensure_valid_config(&cfg).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 2).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 2);
    for steps in [0, 25] {
        gpu.step(steps);
        cpu.step(steps);
        compare(&cpu.snapshot(), &gpu.readback_snapshot().unwrap(), 2e-3);
        compare_totals(&cpu, &mut gpu);
    }
}
