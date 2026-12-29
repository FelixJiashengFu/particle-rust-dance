use hive_core::{
    parse_yaml_config, BarostatMode, EngineState, IntegratorMode, RuntimeOverrides,
    SimulationConfig, ThermostatMode,
};

use super::super::GpuSimulation;

const FLUID: &str = r"
simulation:
  count: 216
  initialLattice: true
  dT: 0.002
  threeDimensions: true
  boundary: Periodic
  integrator: VelocityVerlet
  targetVelocity: 3.6
  langevinGamma: 1.0
  initTemperature: 1.2
  minGridSize: 2.45
  size: { width: 7.48, height: 7.48, depth: 7.48 }
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 10
particles:
  A: { mass: 1.0, distribution: 2.0 }
  B: { mass: 3.0, distribution: 1.0 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.4 }
    A-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
    B-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
";

fn fluid(change: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(FLUID).expect("yaml");
    change(&mut cfg);
    hive_core::ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

/// Runs `cfg` up to `at`, restores the state there in another engine and compares all of it.
/// Returns both engines, or nothing without a GPU.
fn restored(cfg: &SimulationConfig, at: u32) -> Option<[GpuSimulation; 2]> {
    let mut whole = GpuSimulation::new_headless(cfg, 5).ok()?;
    whole.step(at);
    let saved = whole.engine_state().expect("state").to_bytes();
    let mut continued = GpuSimulation::new_headless(cfg, 5).expect("second engine");
    // Whatever the engine did before must not matter.
    continued.step(3);
    let state = EngineState::from_bytes(&saved).expect("round trip");
    continued.restore_engine_state(&state).expect("restore");
    let after = continued.engine_state().expect("state").to_bytes();
    assert!(after == saved, "restoring changed the state");
    Some([whole, continued])
}

fn energy(sim: &GpuSimulation) -> f64 {
    let stats = sim.readback_stats().expect("stats");
    f64::from(stats.sum_ke) + f64::from(stats.sum_pe)
}

#[test]
fn cpu_frames_update_the_viewport_without_resetting_the_timeline() {
    let cfg = fluid(|cfg| cfg.simulation.thermostat = ThermostatMode::NoseHoover);
    let seed = 5 + (1_u64 << 40);
    let Ok(mut gpu) = GpuSimulation::new_headless(&cfg, seed) else {
        eprintln!("No wgpu adapter, skipping cross-engine test");
        return;
    };
    gpu.step(4);
    let (epoch, generation) = (gpu.sim_epoch(), gpu.buffer_generation());
    assert_eq!(gpu.seed(), seed);
    let mut cpu = hive_core::CpuSimulation::from_live_state(
        gpu.base_config(),
        gpu.config(),
        gpu.overrides(),
        gpu.seed(),
        hive_core::CpuEngine::Sparse,
        gpu.engine_state().unwrap(),
    )
    .unwrap();
    for n in [2, 4, 6] {
        cpu.step(n);
        let frame = cpu.engine_state();
        gpu.present_engine_state(&frame).unwrap();
        assert_eq!(
            (gpu.sim_epoch(), gpu.buffer_generation()),
            (epoch, generation)
        );
        assert!(gpu.engine_state().unwrap().to_bytes() == frame.to_bytes());
        assert_eq!(gpu.readback_snapshot().unwrap().step, cpu.step_count());
    }
    gpu.resume_gpu();
    gpu.step(1);
    assert_eq!(gpu.step_count(), 17);
    assert!(gpu.readback_stats().unwrap().sum_pe.is_finite());
}

#[test]
fn live_frames_keep_the_latest_cluster_overlay_by_id_until_restart() {
    let cfg = fluid(|_| {});
    let Ok(mut gpu) = GpuSimulation::new_headless(&cfg, 5) else {
        eprintln!("No wgpu adapter, skipping cluster overlay test");
        return;
    };
    let mut frame = gpu.engine_state().unwrap();
    let count = frame.particles.len();
    for (i, p) in frame.particles.iter_mut().enumerate() {
        // Deliberately sparse IDs in reverse order and a stale solver-side assignment.
        p.meta[1] = (2 * (count - i)) as u32;
        p.meta[2] = 42;
    }
    gpu.restore_engine_state(&frame).unwrap();
    let mut clusters = vec![-1; 2 * count + 1];
    clusters[2 * count] = 15;
    clusters[4] = 9;
    for assignments in [&clusters[..], &[7, -1, 3][..], &[][..]] {
        gpu.upload_clusters(assignments);
        for _ in 0..2 {
            gpu.present_engine_state(&frame).unwrap();
            let mut displayed = gpu.engine_state().unwrap();
            for p in &mut displayed.particles {
                let expected = assignments
                    .get(p.orig_id() as usize)
                    .and_then(|&id| u32::try_from(id).ok());
                assert_eq!(p.cluster_id(), expected, "particle {}", p.orig_id());
                p.meta[2] = 42;
            }
            assert_eq!(displayed.to_bytes(), frame.to_bytes());
        }
    }
    gpu.upload_clusters(&clusters);
    gpu.restore_engine_state(&frame).unwrap();
    gpu.present_engine_state(&frame).unwrap();
    assert_eq!(gpu.engine_state().unwrap().to_bytes(), frame.to_bytes());
}

#[test]
fn a_restored_run_keeps_the_energy_and_the_trajectory() {
    let cfg = fluid(|cfg| cfg.simulation.thermostat = ThermostatMode::None);
    let Some([mut whole, mut continued]) = restored(&cfg, 200) else {
        return;
    };
    let before = energy(&whole);
    whole.step(20);
    continued.step(20);
    // No force is evaluated anew at the seam, so nothing beyond rounding can change.
    assert_eq!(continued.pre_step_force_refreshes, 0);
    let (a, b) = (
        whole.readback_snapshot().expect("snapshot"),
        continued.readback_snapshot().expect("snapshot"),
    );
    for (p, q) in a.unwrapped_positions.iter().zip(&b.unwrapped_positions) {
        for (x, y) in p.iter().zip(q) {
            assert!((x - y).abs() < 2e-4, "{p:?} {q:?}");
        }
    }
    continued.step(1000);
    let drift = (energy(&continued) - before) / 216.0;
    assert!(drift.abs() < 5e-3, "energy per particle changed by {drift}");
}

/// The restored engine starts from the same bits, so that it follows the original for as long as
/// the engine itself repeats a run.
#[test]
fn a_restored_run_repeats_the_uninterrupted_one_bit_for_bit() {
    let modes = [
        ThermostatMode::None,
        ThermostatMode::NoseHoover,
        ThermostatMode::VelocityRescale,
    ];
    let mut configurations =
        modes.map(|thermostat| fluid(|cfg| cfg.simulation.thermostat = thermostat));
    let s = &mut configurations[2].simulation;
    (s.remove_drift, s.barostat) = (30, BarostatMode::CellRescale);
    let search = fluid(|cfg| cfg.simulation.integrator = IntegratorMode::Fire);
    for cfg in configurations.into_iter().chain([search]) {
        let Some([mut whole, mut continued]) = restored(&cfg, 100) else {
            return;
        };
        whole.step(400);
        continued.step(400);
        let bytes = |sim: &GpuSimulation| sim.engine_state().expect("state").to_bytes();
        let s = &cfg.simulation;
        assert!(
            bytes(&whole) == bytes(&continued),
            "{:?} {:?}",
            s.integrator,
            s.thermostat
        );
    }
}

#[test]
fn a_restored_run_keeps_the_thermostat_and_the_box() {
    let nose_hoover = fluid(|cfg| cfg.simulation.thermostat = ThermostatMode::NoseHoover);
    let Some([mut whole, mut continued]) = restored(&nose_hoover, 150) else {
        return;
    };
    let xi = |sim: &GpuSimulation| sim.engine_state().expect("state").nose_hoover_xi;
    assert_ne!(xi(&whole), 0.0);
    whole.step(10);
    continued.step(10);
    let (a, b) = (xi(&whole), xi(&continued));
    assert!((a / b - 1.0).abs() < 1e-3, "{a} {b}");

    let pressure = fluid(|cfg| {
        cfg.simulation.integrator = IntegratorMode::Langevin;
        cfg.simulation.barostat = BarostatMode::CellRescale;
    });
    let [mut whole, mut continued] = restored(&pressure, 155).expect("the GPU is there");
    assert_eq!(whole.barostat_counts().attempted, 15);
    assert_ne!(whole.config().simulation.size, pressure.simulation.size);
    whole.step(10);
    continued.step(10);
    assert_eq!(whole.barostat_counts(), continued.barostat_counts());
    let edge = |sim: &GpuSimulation| sim.config().simulation.size.width;
    assert!((edge(&whole) / edge(&continued) - 1.0).abs() < 1e-4);
}

/// While an override keeps the thermostat off, a restored run has no use for the stage that books
/// its heat. The books must be there all the same when the override ends.
#[test]
fn the_books_outlive_a_pause_of_the_thermostat() {
    for neighbor_skin in [0.0, 0.3] {
        let cfg = fluid(|cfg| {
            cfg.simulation.thermostat = ThermostatMode::VelocityRescale;
            cfg.simulation.neighbor_skin = neighbor_skin;
        });
        let mut pause = RuntimeOverrides::default();
        pause.sim.thermostat = Some(ThermostatMode::None);

        let Ok(mut whole) = GpuSimulation::new_headless(&cfg, 5) else {
            return;
        };
        whole.step(50);
        whole.update_overrides(&pause).expect("pause");
        whole.step(5);
        let saved = whole.engine_state().expect("state");
        assert_ne!(saved.dynamics.exchange.thermostat.value(), 0.0);

        let mut continued = GpuSimulation::new_headless(&cfg, 5).expect("second engine");
        continued.update_overrides(&pause).expect("pause");
        continued.restore_engine_state(&saved).expect("restore");
        let bytes = |sim: &GpuSimulation| sim.engine_state().expect("state").to_bytes();
        assert!(
            bytes(&continued) == saved.to_bytes(),
            "skin {neighbor_skin}"
        );
        for sim in [&mut whole, &mut continued] {
            sim.step(5);
            sim.update_overrides(&RuntimeOverrides::default())
                .expect("resume");
            sim.step(20);
        }
        assert!(bytes(&continued) == bytes(&whole), "skin {neighbor_skin}");
        assert!(continued.conserved_energy().expect("energy").is_some());
    }
}

#[test]
fn restored_particle_ids_do_not_collide_with_new_spawns() {
    let cfg = fluid(|cfg| {
        cfg.simulation.count = 2;
        cfg.simulation.initial_lattice = false;
    });
    let Ok(mut gpu) = GpuSimulation::new_headless(&cfg, 5) else {
        return;
    };
    let mut state = gpu.engine_state().unwrap();
    state.particles[0].meta[1] = 2;
    state.particles[1].meta[1] = 41;
    gpu.restore_engine_state(&state).unwrap();
    assert_eq!(gpu.spawn_particle(0, [2.; 3], [0.; 3]), 42);
    let mut snapshot = gpu.readback_snapshot().unwrap();
    assert_eq!(snapshot.orig_ids, [2, 41, 42]);

    // An external file can contain the largest representable ID. New IDs must
    // still be distinct, even after restoring a checkpoint in this mode.
    snapshot.orig_ids = vec![0, 2, u32::MAX];
    gpu.upload_snapshot(&snapshot).unwrap();
    gpu.spawn_particle(0, [3.; 3], [0.; 3]);
    let saved = gpu.engine_state().unwrap();
    gpu.restore_engine_state(&saved).unwrap();
    gpu.spawn_particle(0, [4.; 3], [0.; 3]);
    assert_eq!(
        gpu.readback_snapshot().unwrap().orig_ids,
        [0, 1, 2, 3, u32::MAX]
    );
}
