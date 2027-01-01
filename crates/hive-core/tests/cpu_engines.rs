use hive_core::{parse_yaml_config, CpuEngine, CpuSimulation, SimulationConfig};

#[test]
fn every_preset_keeps_grid_results_with_the_sparse_index() {
    for preset in hive_core::builtin_presets() {
        let mut cfg = parse_yaml_config(preset.yaml).unwrap();
        // Keep complete unit cells. For random and lattice presets a smaller box
        // population makes this a quick check of the full catalog.
        if cfg.simulation.initial_lattice {
            cfg.simulation.count = 64;
        } else if cfg.simulation.initial_cell.is_none() {
            cfg.simulation.count = cfg.simulation.count.min(120);
        }
        let mut grid = CpuSimulation::new(&cfg, 7);
        let mut sparse = CpuSimulation::try_new_with_engine(&cfg, 7, CpuEngine::Sparse).unwrap();
        for sim in [&mut grid, &mut sparse] {
            sim.step(4);
        }
        assert!(
            grid.engine_state().to_bytes() == sparse.engine_state().to_bytes(),
            "{} differs between grid engines",
            preset.id
        );
        let mut direct = CpuSimulation::try_new_with_engine(&cfg, 7, CpuEngine::Direct).unwrap();
        direct.step(2);
        let stats = direct.stats();
        assert!(
            stats.sum_pe.is_finite() && stats.sum_ke.is_finite() && stats.sum_virial.is_finite(),
            "{} has nonfinite all-pairs totals",
            preset.id
        );
    }
}

#[test]
fn transferring_a_live_run_preserves_clock_residuals_thermostat_and_seed() {
    let mut cfg = fluid();
    cfg.simulation.compensated_drift = true;
    let seed = (1_u64 << 48) + 8;
    let mut active = CpuSimulation::new(&cfg, seed);
    active.step(8);
    let state = active.engine_state();
    assert_ne!(state.nose_hoover_xi, 0.0);
    let mut next = CpuSimulation::from_live_state(
        &cfg,
        active.config(),
        &Default::default(),
        seed,
        CpuEngine::Sparse,
        state,
    )
    .unwrap();
    active.step(3);
    next.step(3);
    assert!(next.engine_state().to_bytes() == active.engine_state().to_bytes());
}

#[test]
fn cpu_brush_applies_a_periodic_kick_and_stops_when_released() {
    use hive_core::{BrushMode, BrushState, ThermostatMode};
    let mut cfg = fluid();
    cfg.simulation.count = 1;
    cfg.simulation.thermostat = ThermostatMode::None;
    let mut frame = CpuSimulation::new(&cfg, 11).snapshot();
    frame.positions[0] = [0.25, 2.0, 0.0];
    frame.velocities[0] = [0.; 3];
    let mut sim = CpuSimulation::from_snapshot(&cfg, &frame, 11).unwrap();
    sim.set_brush(BrushState {
        mode: BrushMode::Attract,
        position: [15.75, 2., 0.],
        radius: 1.,
        strength: 8.,
        ..Default::default()
    });
    sim.step(1);
    let kick = sim.snapshot();
    assert!((kick.forces[0][0] + 4.).abs() < 1e-6);
    assert!(kick.velocities[0][0] < 0.0);
    sim.set_brush(BrushState::default());
    sim.step(1);
    assert_eq!(sim.snapshot().forces[0], [0.; 3]);
}

fn fluid() -> SimulationConfig {
    parse_yaml_config(
        r#"
simulation:
  count: 121
  initialLattice: true
  initTemperature: 0.4
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: noseHoover
  targetVelocity: 1.2
  targetVelocityStrength: 1.0
  dT: 0.002
  minGridSize: 2.5
  size: { width: 16, height: 14 }
particles:
  A: { mass: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
"#,
    )
    .unwrap()
}

#[test]
fn reused_frame_evaluation_recomputes_forces_and_preserves_the_clock() {
    for skin in [0.0, 0.4] {
        let mut cfg = fluid();
        cfg.simulation.neighbor_skin = skin;
        let mut source = CpuSimulation::new(&cfg, 7);
        let mut evaluator = CpuSimulation::new(&cfg, 7);
        for steps in [3, 9, 17] {
            source.step(steps);
            let mut input = source.engine_state();
            input.particles[0].force_pot = [42.; 4];
            let expected = CpuSimulation::from_live_state(
                &cfg,
                &cfg,
                &Default::default(),
                7,
                CpuEngine::Grid,
                input.clone(),
            )
            .unwrap()
            .engine_state();
            let actual = evaluator.evaluate_live_frame(&input).unwrap();
            assert!(expected.to_bytes() == actual.to_bytes());
            input.box_size.width += 1.;
            assert!(evaluator.evaluate_live_frame(&input).is_err());
            assert!(expected.to_bytes() == evaluator.engine_state().to_bytes());
        }
    }
}

#[test]
fn sparse_cells_keep_grid_order_and_checkpoint_resume() {
    for skin in [0.0, 0.4] {
        let mut cfg = fluid();
        cfg.simulation.neighbor_skin = skin;
        cfg.simulation.compensated_drift = true;
        let mut dense = CpuSimulation::new(&cfg, 17);
        let mut sparse = CpuSimulation::try_new_with_engine(&cfg, 17, CpuEngine::Sparse).unwrap();
        assert_eq!(sparse.engine(), CpuEngine::Sparse);
        dense.step(9);
        sparse.step(9);
        assert!(dense.engine_state().to_bytes() == sparse.engine_state().to_bytes());
        let middle = sparse.engine_state();
        sparse.step(6);
        let end = sparse.engine_state();
        sparse.restore_engine_state(&middle).unwrap();
        sparse.step(6);
        assert!(sparse.engine_state().to_bytes() == end.to_bytes());
    }
}

#[test]
fn direct_includes_distant_pairs_across_empty_cells() {
    let mut cfg = fluid();
    cfg.simulation.count = 2;
    cfg.simulation.initial_lattice = false;
    cfg.simulation.size.width = 10.0;
    cfg.simulation.size.height = 10.0;
    cfg.simulation.min_grid_size = 1.0;
    let mut snap = CpuSimulation::new(&cfg, 9).snapshot();
    snap.positions[0] = [1.0, 4.0, 0.0];
    snap.positions[1] = [3.0, 4.0, 0.0];
    let direct =
        CpuSimulation::from_snapshot_with_engine(&cfg, &snap, 9, CpuEngine::Direct).unwrap();
    let mut wide = cfg.clone();
    wide.simulation.min_grid_size = 10.0;
    let reference = CpuSimulation::from_snapshot(&wide, &snap, 9).unwrap();
    assert!(direct.stats().sum_pe < -0.01);
    assert_eq!(direct.stats().sum_pe, reference.stats().sum_pe);
    assert_eq!(direct.stats().sum_virial, reference.stats().sum_virial);
    assert_eq!(
        CpuSimulation::from_snapshot(&cfg, &snap, 9)
            .unwrap()
            .stats()
            .sum_pe,
        0.0
    );
}

#[test]
fn all_searches_agree_on_finite_range_dynamics_and_keep_their_engine_at_reset() {
    for skin in [0.0, 0.3] {
        let mut cfg = fluid();
        cfg.simulation.neighbor_skin = skin;
        cfg.simulation.compensated_drift = true;
        cfg.simulation.three_dimensions = true;
        cfg.simulation.size.depth = 10.0;
        cfg.simulation.count = 216;
        let mut reference = CpuSimulation::new(&cfg, 23);
        reference.step(8);
        let mut expected = reference.engine_state().particles;
        expected.sort_by_key(|p| p.orig_id());
        for engine in [CpuEngine::Sparse, CpuEngine::Direct] {
            let mut sim = CpuSimulation::try_new_with_engine(&cfg, 17, engine).unwrap();
            sim.try_reload_config(&cfg, 23).unwrap();
            assert_eq!(sim.engine(), engine);
            sim.step(8);
            let mut actual = sim.engine_state().particles;
            actual.sort_by_key(|p| p.orig_id());
            for (p, q) in actual.iter().zip(&expected) {
                assert_eq!(p.orig_id(), q.orig_id());
                for (x, y) in p.pos_radius.iter().zip(q.pos_radius) {
                    assert!((x - y).abs() < 1e-5, "{engine:?}: {x} {y}");
                }
                for (x, y) in p.force_pot.iter().zip(q.force_pot) {
                    assert!((x - y).abs() < 2e-5, "{engine:?}: {x} {y}");
                }
            }
        }
    }
}
