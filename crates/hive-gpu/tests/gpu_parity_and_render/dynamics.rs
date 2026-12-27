//! Canonical velocity rescaling, removal of drift and FIRE minimization against the CPU engine
//! and against exact results.

use hive_core::{
    fire, parse_yaml_config, BarostatMode, BoundaryMode, CellSite, CpuSimulation, InitialCell,
    IntegratorMode, ParticleSnapshot, SimulationConfig, ThermostatMode,
};
use hive_gpu::GpuSimulation;

use crate::common::compare_gpu_vs_cpu_parity;

const FLUID: &str = r"
simulation:
  count: 1000
  initialLattice: true
  initTemperature: 1.4
  dT: 0.004
  size: { width: 11.2, height: 11.2, depth: 11.2 }
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: velocityRescale
  thermostatTau: 0.1
  targetVelocity: 3.0
  minGridSize: 2.5
  maxVelocity: 50
particles:
  A: { mass: 1.0, distribution: 1 }
  B: { mass: 5.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    B-B: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
";

const GAS: &str = r"
simulation:
  count: 500
  initTemperature: 0.4
  dT: 0.01
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: velocityRescale
  thermostatTau: 0.02
  targetVelocity: 4.5
  minGridSize: 5
  maxVelocity: 100
particles:
  A: { mass: 1.0, distribution: 1 }
";

fn config(yaml: &str, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(yaml).expect("yaml");
    edit(&mut cfg);
    hive_core::ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

/// Largest difference of two frames, over positions and velocities and all particles.
fn difference(a: &ParticleSnapshot, b: &ParticleSnapshot) -> [f32; 2] {
    let mut place = vec![0; a.len()];
    for (i, &id) in a.orig_ids.iter().enumerate() {
        place[id as usize] = i;
    }
    let mut worst = [0.0f32; 2];
    for (j, &id) in b.orig_ids.iter().enumerate() {
        let i = place[id as usize];
        let dr = a.min_image_delta(a.positions[i], b.positions[j]);
        for (k, d) in dr.iter().enumerate() {
            worst[0] = worst[0].max(d.abs());
            worst[1] = worst[1].max((a.velocities[i][k] - b.velocities[j][k]).abs());
        }
    }
    worst
}

/// Same frame, same seed: the random numbers and the arithmetic of both engines agree.
#[test]
fn velocity_rescaling_agrees_with_the_cpu_step_by_step() {
    let cfg = config(FLUID, |c| c.simulation.remove_drift = 4);
    let mut cpu = CpuSimulation::new(&cfg, 6);
    let mut gpu = GpuSimulation::new_headless(&cfg, 6).expect("engine");
    for (steps, tolerance) in [(1, 2e-5), (9, 2e-4), (40, 5e-3)] {
        cpu.step(steps);
        gpu.step(steps);
        let [dx, dv] = difference(&cpu.snapshot(), &gpu.readback_snapshot().expect("frame"));
        assert!(dx < tolerance && dv < 3.0 * tolerance, "{steps}: {dx} {dv}");
    }
    let ours = gpu.energy_exchange().expect("readback").expect("booked");
    let reference = cpu.energy_exchange().expect("booked");
    let heat = reference.thermostat.value();
    assert!(heat.abs() > 10.0, "{heat}");
    let error = (ours.thermostat.value() - heat).abs();
    assert!(error < 2e-3 * heat.abs(), "{error} of {heat}");
}

/// Without forces the booked heat is the whole change of the kinetic energy, up to the rounding
/// of the kinetic energy itself.
#[test]
fn the_booked_heat_accounts_for_the_kinetic_energy() {
    let cfg = config(GAS, |c| c.simulation.thermostat_tau = 0.5);
    let mut gpu = GpuSimulation::new_headless(&cfg, 3).expect("engine");
    let kinetic = |gpu: &GpuSimulation| f64::from(gpu.readback_stats().expect("stats").sum_ke);
    let start = kinetic(&gpu);
    for _ in 0..4 {
        gpu.step(500);
        let gained = kinetic(&gpu) - start;
        let exchange = gpu.energy_exchange().expect("readback").expect("booked");
        let missing = (exchange.total() - gained).abs();
        assert!(gained > 300.0, "{gained}");
        assert!(missing < 1e-3, "{missing} of {gained}");
    }
}

#[test]
fn an_ideal_gas_has_the_canonical_kinetic_energy() {
    let cfg = config(GAS, |_| {});
    let mut gpu = GpuSimulation::new_headless(&cfg, 9).expect("engine");
    gpu.step(100);
    let mut series = Vec::new();
    gpu.step_recording_stats(3_000, 1, &mut series)
        .expect("series");
    let (dof, kt) = (1_497.0, 1.5);
    let mean = 0.5 * dof * kt;
    let shifts: Vec<f64> = series
        .iter()
        .map(|s| f64::from(s.stats.sum_ke) - mean)
        .collect();
    let n = shifts.len() as f64;
    let variance = 0.5 * dof * kt * kt;
    // The correlation decays by exp(−1/2) per step, which leaves n/4 independent values.
    let average = shifts.iter().sum::<f64>() / n;
    assert!(
        average.abs() < 4.0 * (variance * 4.0 / n).sqrt(),
        "{average}"
    );
    let square = shifts.iter().map(|x| x * x).sum::<f64>() / n;
    assert!(
        (square / variance - 1.0).abs() < 0.15,
        "{square} {variance}"
    );
    let product = shifts.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / n;
    let correlation = product / square;
    assert!(
        (correlation - (-0.5f64).exp()).abs() < 0.05,
        "{correlation}"
    );
}

#[test]
fn drift_is_removed_and_volume_moves_are_booked() {
    let cfg = config(FLUID, |c| {
        let s = &mut c.simulation;
        s.remove_drift = 5;
        s.dt = 0.002;
        s.barostat = BarostatMode::CellRescale;
        s.target_pressure = 1.0;
    });
    let mut frame = CpuSimulation::new(&cfg, 2).snapshot();
    for v in &mut frame.velocities {
        v[1] -= 0.4;
    }
    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    gpu.step(1);
    let start = gpu.conserved_energy().expect("readback").expect("booked");
    gpu.step(299);
    let frame = gpu.readback_snapshot().expect("frame");
    let mut momentum = [0.0f64; 3];
    for (v, &kind) in frame.velocities.iter().zip(&frame.types) {
        for (sum, &c) in momentum.iter_mut().zip(v) {
            *sum += [1.0, 5.0][kind as usize] * f64::from(c);
        }
    }
    assert!(momentum.iter().all(|p| p.abs() < 3e-2), "{momentum:?}");
    let exchange = gpu.energy_exchange().expect("readback").expect("booked");
    let mass: f64 = frame.types.iter().map(|&k| [1.0, 5.0][k as usize]).sum();
    let removed = exchange.drift_removal.value() / (-0.08 * mass);
    assert!((0.7..1.01).contains(&removed), "{removed}");
    assert!(gpu.barostat_counts().accepted > 0 && exchange.volume_moves != 0.0);
    let end = gpu.conserved_energy().expect("readback").expect("booked");
    assert!(
        (end - start).abs() / 1e3 < 5e-3,
        "{start} {end} {exchange:?}"
    );
}

const FCC: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.0],
];

fn crystal(edit: impl FnOnce(&mut SimulationConfig)) -> (SimulationConfig, ParticleSnapshot) {
    let cfg = config(FLUID, |c| {
        c.particles.truncate(1);
        c.pairwise.truncate(1);
        let s = &mut c.simulation;
        s.integrator = IntegratorMode::Fire;
        s.thermostat = ThermostatMode::None;
        s.initial_lattice = false;
        s.count = 500;
        s.size = [7.75; 3].into();
        s.force_tolerance = Some(0.003);
        s.initial_cell = Some(InitialCell {
            repeat: [5; 3],
            sites: FCC.map(|at| CellSite { species: None, at }).to_vec(),
        });
        edit(c);
    });
    let mut frame = CpuSimulation::new(&cfg, 1).snapshot();
    for (i, p) in frame.positions.iter_mut().enumerate() {
        for (k, x) in p.iter_mut().enumerate() {
            // Integers give the same noise on every platform.
            let n = ((i * 3 + k) as u32 + 1).wrapping_mul(0x9E37_79B9);
            let n = (n ^ (n >> 15)).wrapping_mul(0x85EB_CA6B);
            let u = ((n ^ (n >> 13)) >> 8) as f32 / 16_777_216.0;
            *x = (*x + 0.16 * (u - 0.5)).rem_euclid(7.75);
        }
    }
    frame.unwrapped_positions.clone_from(&frame.positions);
    (cfg, frame)
}

#[test]
fn a_perturbed_crystal_returns_to_the_lattice_and_stays_there() {
    let (cfg, frame) = crystal(|_| {});
    let lattice = CpuSimulation::new(&cfg, 1).stats().sum_pe / 500.0;
    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    gpu.step(200);
    let report = gpu.minimization().expect("readback").expect("fire");
    assert!(report.converged && report.max_force <= 0.003, "{report:?}");
    let stats = gpu.readback_stats().expect("stats");
    assert_eq!(stats.sum_ke, 0.0);
    assert!((stats.sum_pe / 500.0 - lattice).abs() < 3e-6 * lattice.abs());

    let mut cpu = CpuSimulation::from_snapshot(&cfg, &frame, 1).expect("frame");
    cpu.step(200);
    let reference = cpu.minimization().expect("fire");
    let (a, b) = (report.force_evaluations, reference.force_evaluations);
    assert!(a.abs_diff(b) <= 3, "{a} and {b} evaluations");

    // Neither the passes nor the skipped steps after a look at the state change anything.
    let bytes = |gpu: &GpuSimulation| {
        let state = gpu.engine_state().expect("state");
        (
            bytemuck::cast_slice::<_, u8>(&state.particles).to_vec(),
            state.dynamics.fire,
        )
    };
    let before = bytes(&gpu);
    gpu.step(40);
    assert!(bytes(&gpu) == before);
    for _ in 0..8 {
        gpu.step(200);
    }
    assert!(bytes(&gpu) == before);
    assert_eq!(gpu.step_count(), 1_840);

    // Another tolerance starts a new search from here, and leaving the search stops nothing else.
    let mut overrides = hive_core::RuntimeOverrides::default();
    overrides.set_param("simulation.forceTolerance", 5e-4);
    gpu.update_overrides(&overrides).expect("overrides");
    gpu.step(300);
    let report = gpu.minimization().expect("readback").expect("fire");
    assert!(report.max_force < 1.5e-3, "{report:?}");
}

#[test]
fn spawning_into_a_full_buffer_preserves_nose_hoover_history() {
    let cfg = config(GAS, |c| {
        c.simulation.thermostat = ThermostatMode::NoseHoover;
        c.simulation.count = 64;
    });
    let run = |capacity| {
        let mut gpu = GpuSimulation::new_headless_with_capacity(&cfg, 3, capacity).unwrap();
        assert_eq!(gpu.particle_cap(), capacity);
        gpu.step(40);
        let before = gpu.engine_state().unwrap();
        assert_ne!(before.nose_hoover_xi, 0.0);
        // The new particle is at rest in an ideal gas: all four totals stay the same.
        assert_eq!(gpu.spawn_particle(0, [1.0; 3], [0.0; 3]), 64);
        let after = gpu.engine_state().unwrap();
        assert_eq!(after.nose_hoover_xi, before.nose_hoover_xi);
        assert_eq!(
            bytemuck::bytes_of(&after.stats),
            bytemuck::bytes_of(&before.stats)
        );
        gpu.step(120);
        gpu.engine_state().unwrap().to_bytes()
    };
    assert!(
        run(64) == run(128),
        "the trajectory depends on preallocation"
    );
}

#[test]
fn leaving_an_active_fire_search_clears_the_kinetic_totals_immediately() {
    for skin in [0.0, 0.3] {
        let (cfg, frame) = crystal(|c| c.simulation.neighbor_skin = skin);
        let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
        gpu.step(5);
        let before = gpu.readback_stats().expect("search totals");
        assert!(before.sum_ke > 0.0);

        let mut settings = hive_core::RuntimeOverrides::default();
        settings.sim.integrator = Some(IntegratorMode::VelocityVerlet);
        gpu.update_overrides(&settings).expect("leave FIRE");
        let (frame, stats) = gpu.readback_snapshot_with_stats().expect("stopped state");
        assert!(frame.velocities.iter().all(|v| *v == [0.0; 3]));
        assert_eq!((stats.sum_v2, stats.sum_ke), (0.0, 0.0));
        assert_eq!(stats.sum_pe, before.sum_pe);
        assert_eq!(stats.sum_virial, before.sum_virial);
    }
}

#[test]
fn a_fire_step_agrees_with_the_cpu_for_all_boundaries() {
    for (boundary, three_dimensions, compensated) in [
        (BoundaryMode::Periodic, true, false),
        (BoundaryMode::Periodic, true, true),
        (BoundaryMode::Reflect, true, false),
        (BoundaryMode::Reflect, false, true),
        (BoundaryMode::SoftWall, false, false),
    ] {
        let label = format!("{boundary:?} 3d={three_dimensions} compensated={compensated}");
        let (cfg, frame) = crystal(|c| {
            let s = &mut c.simulation;
            s.boundary = boundary;
            s.compensated_drift = compensated;
            s.wall_sigma = 1.0;
            if !three_dimensions {
                s.three_dimensions = false;
                s.count = 64;
                s.initial_cell = Some(InitialCell {
                    repeat: [8, 8, 1],
                    sites: vec![CellSite {
                        species: None,
                        at: [0.3, 0.4, 0.0],
                    }],
                });
            }
        });
        let mut cpu = CpuSimulation::from_snapshot(&cfg, &frame, 1).expect("frame");
        let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
        for (steps, tolerance) in [(1, 5e-6), (29, 1e-3)] {
            cpu.step(steps);
            gpu.step(steps);
            let [dx, dv] = difference(&cpu.snapshot(), &gpu.readback_snapshot().expect("frame"));
            assert!(
                dx < tolerance && dv < 60.0 * tolerance,
                "{label}, {steps}: {dx} {dv}"
            );
        }
        let state = |s: hive_core::EngineState| s.dynamics.fire;
        let (a, b) = (
            state(cpu.engine_state()),
            state(gpu.engine_state().expect("state")),
        );
        assert_eq!(
            (a.evaluations, a.status),
            (b.evaluations, b.status),
            "{label}"
        );
        assert!((a.dt / b.dt - 1.0).abs() < 1e-5, "{label}: {a:?} {b:?}");
    }
}

#[test]
fn silicon_forces_reach_the_search_on_the_gpu() {
    let yaml = hive_core::find_preset("06_stillinger_weber_3d")
        .expect("preset")
        .yaml
        .replace("velocityVerlet", "fire");
    compare_gpu_vs_cpu_parity(&yaml, 8, 3, 5e-3, 5e-3);
}

#[test]
fn results_do_not_depend_on_the_batches() {
    let (search, frame) = crystal(|c| c.simulation.force_tolerance = None);
    let rescaling = config(FLUID, |c| c.simulation.remove_drift = 7);
    let start = CpuSimulation::new(&rescaling, 4).snapshot();
    for (cfg, frame) in [(rescaling, start), (search, frame)] {
        let run = |calls: &[u32]| {
            let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
            for &passes in calls {
                gpu.step(passes);
            }
            gpu.engine_state().expect("state").to_bytes()
        };
        assert!(run(&[150]) == run(&[1, 70, 64, 5, 10]));
    }
}

#[test]
fn the_shader_has_the_parameters_of_the_cpu_engine() {
    let shader = hive_gpu::shaders::FIRE;
    for line in [
        format!("const DELAY: u32 = {}u;", fire::DELAY),
        format!("const GROW: f32 = {:?};", fire::GROW),
        format!("const SHRINK: f32 = {:?};", fire::SHRINK),
        format!("const ALPHA_START: f32 = {:?};", fire::ALPHA_START),
        format!("const ALPHA_SHRINK: f32 = {:?};", fire::ALPHA_SHRINK),
        format!("const LONGEST: f32 = {:?};", fire::LONGEST),
        format!("const SHORTEST: f32 = {:?};", fire::SHORTEST),
        format!("const MAX_UPHILL: u32 = {}u;", fire::MAX_UPHILL),
    ] {
        assert!(shader.contains(&line), "{line}");
    }
}
