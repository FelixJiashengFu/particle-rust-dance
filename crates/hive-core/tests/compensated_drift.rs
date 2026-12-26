use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, AuxParticleGpu, BoundaryMode,
    CpuSimulation, EngineState, IntegratorMode, ParticleGpu, SimulationConfig,
};

const EXAMPLE: &str = include_str!("../../../tools/examples/compensated-drift.yml");

fn ballistic(cfg: &SimulationConfig, start: [f32; 3], velocity: [f32; 3]) -> CpuSimulation {
    let p = ParticleGpu {
        pos_radius: [start[0], start[1], start[2], 0.5],
        vel_inv_mass: [velocity[0], velocity[1], velocity[2], 1.0],
        meta: [0, 17, u32::MAX, 0],
        ..Default::default()
    };
    let aux = AuxParticleGpu {
        unwrapped_local: [start[0], start[1], start[2], 0.0],
    };
    CpuSimulation::from_particles(cfg, vec![p], vec![aux], 42)
}

#[test]
fn free_flight_accumulates_below_a_float_spacing_in_both_integrators() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    ensure_valid_config(&cfg).unwrap();
    assert!(
        parse_yaml_config(&serialize_yaml_config(&cfg).unwrap())
            .unwrap()
            .simulation
            .compensated_drift
    );
    let start = [8192.0, 12000.0, 15360.0];
    for integrator in [IntegratorMode::VelocityVerlet, IntegratorMode::Langevin] {
        cfg.simulation.integrator = integrator;
        cfg.simulation.langevin_gamma = 0.0;
        for boundary in [
            BoundaryMode::Periodic,
            BoundaryMode::Reflect,
            BoundaryMode::SoftWall,
        ] {
            cfg.simulation.boundary = boundary;
            let mut sim = ballistic(&cfg, start, [1.0, -1.0, 0.5]);
            sim.step(1024);
            let snap = sim.snapshot();
            assert_eq!(snap.positions[0], [8192.25, 11999.75, 15360.125]);
            assert_eq!(snap.positions, snap.unwrapped_positions);
        }
    }
}

#[test]
fn wrapped_and_continuous_positions_accumulate_independently() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.three_dimensions = false;
    let mut sim = ballistic(&cfg, [0.0, 32767.875, 0.0], [-1.0, 1.0, 0.0]);
    sim.step(1024);
    let snap = sim.snapshot();
    assert_eq!(snap.positions[0], [32767.75, 0.125, 0.0]);
    assert_eq!(snap.unwrapped_positions[0], [-0.25, 32768.125, 0.0]);
    let mut wall = cfg;
    wall.simulation.boundary = BoundaryMode::Reflect;
    let mut sim = ballistic(&wall, [0.125, 12000.0, 0.0], [-1.0, 1.0, 0.0]);
    sim.step(1024);
    let snap = sim.snapshot();
    assert!(snap.velocities[0][0] > 0.0);
    assert_eq!(snap.positions[0][1], 12000.25);
    assert_eq!(snap.positions, snap.unwrapped_positions);
}

#[test]
fn checkpoint_keeps_residuals_and_rejects_truncation_or_a_different_mode() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    let mut sim = ballistic(&cfg, [8192.0, 12000.0, 15360.0], [1.0, -1.0, 0.5]);
    sim.step(5);
    let bytes = sim.engine_state().to_bytes();
    let saved = EngineState::from_bytes(&bytes).unwrap();
    assert_eq!(bytes, saved.to_bytes());
    assert_ne!(saved.aux[1].unwrapped_local[0], 0.0);
    assert!(EngineState::from_bytes(&bytes[..bytes.len() - 32]).is_err());
    sim.step(11);
    let expected = sim.engine_state().to_bytes();
    sim.restore_engine_state(&saved).unwrap();
    sim.step(11);
    assert_eq!(sim.engine_state().to_bytes(), expected);
    cfg.simulation.compensated_drift = false;
    let mut legacy = CpuSimulation::new(&cfg, 42);
    let before = legacy.engine_state().to_bytes();
    assert_eq!(before.len() + 32, bytes.len());
    assert!(legacy.restore_engine_state(&saved).is_err());
    assert_eq!(before, legacy.engine_state().to_bytes());
    assert!(sim.restore_engine_state(&legacy.engine_state()).is_err());
    assert_eq!(expected, sim.engine_state().to_bytes());
}

#[test]
fn parallel_sort_carries_each_particles_own_residuals() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.count = 16400;
    let initial = CpuSimulation::new(&cfg, 123).engine_state();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut sim = CpuSimulation::new(&cfg, 123);
                sim.restore_engine_state(&initial).unwrap();
                sim.step(13);
                sim.engine_state().to_bytes()
            })
    };
    assert_eq!(run(1), run(4));
}
