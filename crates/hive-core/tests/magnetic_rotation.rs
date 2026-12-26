use glam::DVec3;
use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, AuxParticleGpu, CpuSimulation,
    IntegratorMode, ParticleGpu, SimulationConfig,
};

const EXAMPLE: &str = include_str!("../../../tools/examples/cyclotron.yml");

fn orbit(cfg: &SimulationConfig, initial: [f32; 3]) -> CpuSimulation {
    let particle = ParticleGpu {
        pos_radius: [16., 16., 16., 0.2],
        vel_inv_mass: [
            initial[0],
            initial[1],
            initial[2],
            cfg.particles[0].def.mass.recip(),
        ],
        meta: [0, 0, u32::MAX, 0],
        ..Default::default()
    };
    let aux = AuxParticleGpu {
        unwrapped_local: [16., 16., 16., 0.],
    };
    CpuSimulation::from_particles(cfg, vec![particle], vec![aux], 1)
}

#[test]
fn a_magnetic_field_does_no_work_and_the_orbit_has_the_right_center_and_radius() {
    let cfg = parse_yaml_config(EXAMPLE).unwrap();
    ensure_valid_config(&cfg).unwrap();
    let cfg = parse_yaml_config(&serialize_yaml_config(&cfg).unwrap()).unwrap();
    assert!(cfg.simulation.magnetic_rotation);
    let mut sim = orbit(&cfg, [1., 0., 0.]);
    assert_eq!(sim.snapshot().forces[0], [0., -2., 0.]);
    for _ in 0..100 {
        sim.step(100);
        let frame = sim.snapshot();
        let [x, y, z] = frame.positions[0];
        let [vx, vy, vz] = frame.velocities[0];
        assert!((sim.stats().sum_ke - 0.5).abs() < 2e-5);
        assert!(((x - 16.0).hypot(y - 15.5) - 0.5).abs() < 3e-5);
        assert_eq!((z, vz), (16., 0.));
        assert_eq!(frame.forces[0], [2.0 * vy, -2.0 * vx, 0.]);
        let theta = 2.0 * f64::from(cfg.simulation.dt).atan() * sim.step_count() as f64;
        assert!((theta.cos() - f64::from(vx)).abs() < 2e-5);
        assert!((theta.sin() + f64::from(vy)).abs() < 2e-5);
    }
    let before = sim.engine_state();
    sim.step(25);
    let expected = sim.engine_state().to_bytes();
    sim.restore_engine_state(&before).unwrap();
    sim.step(25);
    assert_eq!(sim.engine_state().to_bytes(), expected);
}

#[test]
fn phase_converges_quadratically_for_both_drift_splittings_and_both_charge_signs() {
    for mode in [IntegratorMode::VelocityVerlet, IntegratorMode::Langevin] {
        for charge in [-1., 1.] {
            let error = |dt: f32, steps| {
                let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
                cfg.particles[0].def.charge = charge;
                cfg.simulation.dt = dt;
                cfg.simulation.integrator = mode;
                cfg.simulation.langevin_gamma = 0.;
                let mut sim = orbit(&cfg, [1., 0., 0.25]);
                sim.step(steps);
                let frame = sim.snapshot();
                let theta = f64::from(charge) * 2.0 * sim.sim_time();
                let exact = DVec3::new(theta.cos(), -theta.sin(), 0.25);
                assert!((frame.positions[0][2] - 18.5).abs() < 2e-5);
                (DVec3::from_array(frame.velocities[0].map(f64::from)) - exact).length()
            };
            let ratio = error(0.02, 500) / error(0.01, 1000);
            assert!((3.7..4.3).contains(&ratio), "{mode:?} {charge} {ratio}");
        }
    }
}

#[test]
fn rotation_preserves_velocity_parallel_to_a_tilted_field_and_handles_stiff_fields() {
    let yaml = EXAMPLE.replace("bx: 0, by: 0, bz: 2", "bx: 2, by: -1, bz: 3");
    let cfg = parse_yaml_config(&yaml).unwrap();
    let mut sim = orbit(&cfg, [0.3, 1.1, 0.1]);
    let b = DVec3::new(2., -1., 3.);
    let v0 = DVec3::from_array(sim.snapshot().velocities[0].map(f64::from));
    sim.step(2048);
    let v1 = DVec3::from_array(sim.snapshot().velocities[0].map(f64::from));
    assert!((b.dot(v0) - b.dot(v1)).abs() < 2e-5);
    assert!((v0.length() - v1.length()).abs() < 2e-5);
    let mut cfg = parse_yaml_config(&EXAMPLE.replace("bz: 2", "bz: 1e25")).unwrap();
    let mut sim = orbit(&cfg, [1., 0., 0.]);
    sim.step(1);
    assert!((sim.stats().sum_ke - 0.5).abs() < 1e-5);
    cfg.simulation.integrator = IntegratorMode::Minimize;
    assert!(ensure_valid_config(&cfg).is_err());
}
