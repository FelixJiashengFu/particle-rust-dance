use super::*;
use hive_core::{parse_yaml_config, CpuEngine, CpuSimulation, RuntimeOverrides};

fn example() -> SimulationConfig {
    parse_yaml_config(DEMO).unwrap()
}

#[test]
fn a_pending_handover_can_be_cancelled_without_losing_the_live_solver() {
    let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
        return;
    };
    let cfg = example();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 123).unwrap());
    let path = Some(Path::new(&path));
    live.select(EngineChoice::Sparse, None).unwrap();
    live.step(2).unwrap();
    let start = live.gpu.engine_state().unwrap();
    assert!(!live.select_interactive(EngineChoice::Openmm, path).unwrap());
    live.cancel_connection();
    assert_eq!(live.current(), EngineChoice::Sparse);
    assert!(live.gpu.engine_state().unwrap().to_bytes() == start.to_bytes());
    live.step(2).unwrap();
    assert_eq!(live.gpu.step_count(), 4);
    // Reject an out-of-date candidate even if its own initialization succeeds.
    assert!(!live.select_interactive(EngineChoice::Openmm, path).unwrap());
    live.step(1).unwrap();
    assert!(live.select_interactive(EngineChoice::Openmm, path).is_err());
    assert_eq!(live.current(), EngineChoice::Sparse);
    assert_eq!(live.gpu.step_count(), 5);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(25);
    while !live.select_interactive(EngineChoice::Lammps, path).unwrap() {
        assert!(std::time::Instant::now() < deadline);
        assert_eq!(live.current(), EngineChoice::Sparse);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(live.current(), EngineChoice::Lammps);
    live.step(3).unwrap();
    assert_eq!(live.gpu.step_count(), 8);
}

#[test]
fn external_2d_wca_crossing_keeps_ids_and_unwrapped_positions() {
    let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
        return;
    };
    let cfg = parse_yaml_config(
        r"
simulation:
  count: 3
  size: {width: 10, height: 10}
  dT: 0.001
  boundary: periodic
  threeDimensions: false
  minGridSize: 2.0
  integrator: velocityVerlet
  thermostat: none
particles:
  A: {mass: 1, distribution: 1}
interactions:
  wca:
    A-A: {sigma: 1.0, epsilon: 1.0}
",
    )
    .unwrap();
    let mut initial = CpuSimulation::new(&cfg, 4).snapshot();
    initial.positions = vec![[9.9999, 1., 0.], [1.04, 1., 0.], [5., 5., 0.]];
    initial.unwrapped_positions = vec![[19.9999, 1., 0.], [1.04, 1., 0.], [5., 5., 0.]];
    initial.velocities = vec![[0.5, 0., 0.], [0., 0., 0.], [0., 0., 0.]];
    initial.orig_ids = vec![18, 5, 202];
    initial.step = 50;
    initial.sim_time = 0.05;
    for choice in [EngineChoice::Openmm, EngineChoice::Lammps] {
        let mut live =
            Live::new(GpuSimulation::new_headless_from_snapshot(&cfg, &initial).unwrap());
        live.select(choice, Some(Path::new(&path))).unwrap();
        live.step(2).unwrap();
        let frame = live.gpu.readback_snapshot().unwrap();
        let i = frame.orig_ids.iter().position(|&id| id == 18).unwrap();
        assert_eq!(frame.step, 52);
        assert!(frame.positions[i][0] < 0.002);
        assert!(frame.unwrapped_positions[i][0] > 20.);
        assert!(frame.forces[i][0] < 0.0);
        assert_eq!(frame.velocities[i][2], 0.);
    }
}

#[test]
fn selecting_a_missing_engine_does_not_mutate_the_current_frame() {
    let Ok(gpu) = GpuSimulation::new_headless(&example(), 4) else {
        return;
    };
    let mut live = Live::new(gpu);
    live.select(EngineChoice::Sparse, None).unwrap();
    live.step(2).unwrap();
    let before = live.gpu.engine_state().unwrap();
    let missing = tempfile::tempdir().unwrap();
    assert!(live
        .select(
            EngineChoice::Lammps,
            Some(&missing.path().join("python.exe"))
        )
        .is_err());
    assert_eq!(live.current(), EngineChoice::Sparse);
    assert!(live.gpu.engine_state().unwrap().to_bytes() == before.to_bytes());
    live.step(2).unwrap();
    assert_eq!(live.gpu.step_count(), 4);
}

#[test]
fn native_is_always_first_and_an_unsupported_switch_does_not_replace_the_run() {
    assert_eq!(EngineChoice::default(), EngineChoice::Native);
    assert_eq!(EngineChoice::ALL[0], EngineChoice::Native);
    let cfg = parse_yaml_config(hive_core::builtin_presets()[0].yaml).unwrap();
    assert!(external::parameters(&cfg).is_err());
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 42) else {
        eprintln!("No adapter");
        return;
    };
    let mut live = Live::new(gpu);
    assert_eq!(live.current(), EngineChoice::Native);
    live.step(2).unwrap();
    live.select(EngineChoice::Cpu, None).unwrap();
    let before = live.gpu.engine_state().unwrap();
    assert!(live.select(EngineChoice::Openmm, None).is_err());
    assert_eq!(live.current(), EngineChoice::Cpu);
    assert!(before.to_bytes() == live.gpu.engine_state().unwrap().to_bytes());
    live.step(1).unwrap();
    assert_eq!(live.gpu.step_count(), 3);
}

#[test]
fn native_switches_follow_the_same_live_frame_time_and_identity() {
    let cfg = example();
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 123) else {
        eprintln!("No adapter");
        return;
    };
    let mut live = Live::new(gpu);
    let epoch = live.gpu.sim_epoch();
    let mut steps = 0;
    for choice in [
        EngineChoice::Cpu,
        EngineChoice::Sparse,
        EngineChoice::Direct,
        EngineChoice::Precision,
        EngineChoice::Yoshida,
        EngineChoice::Native,
    ] {
        let before = live.gpu.engine_state().unwrap();
        live.select(choice, None).unwrap();
        assert_eq!(live.current(), choice);
        let after = live.gpu.engine_state().unwrap();
        assert_eq!(before.step, after.step);
        assert_eq!(before.sim_time, after.sim_time);
        assert_eq!(live.gpu.sim_epoch(), epoch);
        let ordered = |mut state: hive_core::EngineState| {
            state.particles.sort_by_key(|p| p.orig_id());
            state
                .particles
                .into_iter()
                .map(|p| (p.orig_id(), p.pos_radius, p.vel_inv_mass))
                .collect::<Vec<_>>()
        };
        assert_eq!(ordered(before), ordered(after));
        let cluster = 1 + steps as i32;
        live.gpu.upload_clusters(&[cluster; 216]);
        live.step(3).unwrap();
        steps += 3;
        assert_eq!(live.gpu.step_count(), steps);
        assert_eq!(live.gpu.particle_count(), 216);
        let frame = live.gpu.engine_state().unwrap();
        for p in frame.particles {
            assert_eq!(p.cluster_id(), Some(cluster as u32));
        }
    }
}

#[test]
fn the_example_runs_on_both_installed_providers_and_hands_back_to_gpu() {
    let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
        eprintln!("Set HIVE_ENGINE_TEST_PYTHON to exercise the optional packages");
        return;
    };
    let cfg = example();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 123).unwrap());
    live.step(4).unwrap();
    let mut reference = CpuSimulation::from_live_state(
        &cfg,
        &cfg,
        &RuntimeOverrides::default(),
        123,
        CpuEngine::Direct,
        live.gpu.engine_state().unwrap(),
    )
    .unwrap();
    for choice in [
        EngineChoice::Openmm,
        EngineChoice::Lammps,
        EngineChoice::Native,
    ] {
        live.select(choice, Some(Path::new(&path))).unwrap();
        assert_eq!(live.current(), choice);
        println!("Using {:?}", live.provider());
        let cluster = live.gpu.step_count() as i32;
        live.gpu.upload_clusters(&[cluster; 216]);
        live.step(3).unwrap();
        reference.step(3);
        let mut actual = live.gpu.engine_state().unwrap();
        assert_eq!(actual.step, reference.step_count());
        let mut expected = reference.engine_state();
        actual.particles.sort_by_key(|p| p.orig_id());
        expected.particles.sort_by_key(|p| p.orig_id());
        for (p, q) in actual.particles.iter().zip(&expected.particles) {
            assert_eq!(p.orig_id(), q.orig_id());
            assert_eq!(p.cluster_id(), Some(cluster as u32));
            for k in 0..3 {
                assert!((p.pos_radius[k] - q.pos_radius[k]).abs() < 1e-4);
                assert!((p.vel_inv_mass[k] - q.vel_inv_mass[k]).abs() < 1e-4);
            }
        }
        assert!((actual.stats.sum_pe - expected.stats.sum_pe).abs() < 0.01);
    }
}

#[test]
fn automatic_grid_does_not_consume_trial_steps() {
    for (edge, expected) in [(7.6, "Grid"), (50., "Sparse"), (18., "")] {
        let mut cfg = example();
        let s = &mut cfg.simulation;
        s.size.width = edge;
        s.size.height = edge;
        s.size.depth = edge;
        let Ok(gpu) = GpuSimulation::new_headless(&cfg, 42) else {
            return;
        };
        let mut live = Live::new(gpu);
        live.step(5).unwrap();
        let mut before = live.gpu.engine_state().unwrap();
        live.select(EngineChoice::Auto, None).unwrap();
        assert!(matches!(live.provider(), AUTO_GRID | AUTO_SPARSE));
        assert!(live.provider().ends_with(expected), "{}", live.provider());
        let mut after = live.gpu.engine_state().unwrap();
        assert_eq!((before.step, before.sim_time), (after.step, after.sim_time));
        before.particles.sort_by_key(|p| p.orig_id());
        after.particles.sort_by_key(|p| p.orig_id());
        for (a, b) in before.particles.iter().zip(&after.particles) {
            assert_eq!(a.pos_radius, b.pos_radius);
            assert_eq!(a.vel_inv_mass, b.vel_inv_mass);
        }
        live.step(2).unwrap();
        live.select(EngineChoice::Native, None).unwrap();
        assert_eq!(live.gpu.step_count(), 7);
    }
}

#[test]
fn switching_precision_modes_does_not_round_through_the_viewport() {
    let cfg = example();
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 42) else {
        eprintln!("No adapter");
        return;
    };
    let mut live = Live::new(gpu);
    live.select(EngineChoice::Precision, None).unwrap();
    live.step(5).unwrap();
    let native = |live: &Live| {
        let Solver::Cpu(_, Some(cpu)) = &live.solver else {
            panic!("Expected CPU");
        };
        cpu.precision_state().unwrap().clone()
    };
    let before = native(&live);
    assert!(before
        .particles
        .iter()
        .any(|p| p.position.as_vec3().as_dvec3() != p.position));
    live.select(EngineChoice::Yoshida, None).unwrap();
    assert_eq!(native(&live), before);
    let viewport = live.gpu.engine_state().unwrap().to_bytes();
    let mut rejected = RuntimeOverrides::default();
    rejected.sim.thermostat = Some(hive_core::ThermostatMode::Langevin);
    assert!(live.update_overrides(&rejected).is_err());
    assert_eq!(live.gpu.engine_state().unwrap().to_bytes(), viewport);
    assert_eq!(native(&live), before);
    let mut edit = RuntimeOverrides::default();
    edit.set_param("simulation.neighborSkin", 0.3);
    live.update_overrides(&edit).unwrap();
    assert_eq!(native(&live), before);
    live.step(4).unwrap();
    assert_eq!(live.gpu.step_count(), 9);
    live.select(EngineChoice::Precision, None).unwrap();
    assert_eq!(live.current(), EngineChoice::Precision);
}
