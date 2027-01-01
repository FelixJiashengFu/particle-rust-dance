//! Independent energy differences and integration invariants of the native f64 CPU solver.
use hive_core::force_check::{check_f64, Outcome, Settings};
use hive_core::{
    parse_yaml_config, BarostatMode, BoundaryMode, CpuEngine, CpuSimulation, EngineState,
    IntegratorMode, SimulationConfig, ThermostatMode,
};

const FLUID: &str = include_str!("../../../tools/examples/engine-switch.yml");
const MORSE: &str = include_str!("../../../tools/examples/switched-morse.yml");
const MIXTURE: &str = include_str!("../../../tools/examples/velocity-rescale.yml");
const COPPER: &str = include_str!("../../../tools/examples/metals/copper-nickel.yml");

fn start(cfg: &SimulationConfig) -> CpuSimulation {
    CpuSimulation::try_new_with_engine(cfg, 42, CpuEngine::F64).unwrap()
}

fn check_gradient(cfg: &SimulationConfig) {
    let mut sim = start(cfg);
    sim.step(5);
    let tensor = sim.pressure_tensor();
    let point = sim.precision_totals().unwrap();
    let dims = if cfg.simulation.three_dimensions {
        3
    } else {
        2
    };
    let pressure = tensor.0[..dims].iter().sum::<f64>() / dims as f64;
    assert!((point.pressure - pressure).abs() < 1e-11 * (1. + pressure.abs()));
    let report = check_f64(
        &sim,
        &sim.snapshot(),
        Some(tensor),
        Settings {
            sample: 5,
            ..Default::default()
        },
    )
    .unwrap();
    let bulk = report.bulk.as_ref().unwrap();
    assert_eq!(report.outcome, Outcome::Pass, "{}: {report:?}", cfg.name);
    assert!(
        report.max_force_error < 1e-7,
        "{}: {}",
        cfg.name,
        report.max_force_error
    );
    // The independent strain stencil reports a conservative uncertainty for
    // extensive energies. Check its measured errors separately at tighter scales.
    assert!(
        bulk.virial.absolute_error < 5e-7,
        "{}",
        bulk.virial.absolute_error
    );
    assert!(bulk.pressure.iter().all(|v| v.absolute_error < 1e-9));
    assert!(
        bulk.energy.absolute_error < 1e-9,
        "{}",
        bulk.energy.absolute_error
    );
    assert_eq!(bulk.energy.engine, point.potential_energy);
    assert_eq!(bulk.virial.engine, point.virial);
}

#[test]
fn actual_double_state_agrees_with_independent_energies_and_strains() {
    for case in [FLUID, MORSE, COPPER] {
        let mut cfg = parse_yaml_config(case).unwrap();
        cfg.simulation.barostat = BarostatMode::None;
        cfg.simulation.neighbor_skin = 0.3;
        check_gradient(&cfg);
    }
}

#[test]
fn sub_ulp_motion_accumulates_across_calls_and_checkpoint_boundaries() {
    let mut cfg = parse_yaml_config(FLUID).unwrap();
    cfg.pairwise.clear();
    cfg.simulation.count = 1;
    cfg.simulation.size.width = 16384.0;
    cfg.simulation.dt = 0.001;
    cfg.simulation.compensated_drift = true;
    let mut frame = start(&cfg).snapshot();
    frame.positions[0] = [8192.0, 1.0, 2.0];
    frame.unwrapped_positions[0] = frame.positions[0];
    frame.velocities[0] = [1.0e-3, 0.0, 0.0];
    let mut sim =
        CpuSimulation::from_snapshot_with_engine(&cfg, &frame, 42, CpuEngine::F64).unwrap();
    for _ in 0..30 {
        sim.step(1);
    }
    let expected = 8192.0 + 30.0 * f64::from(cfg.simulation.dt) * f64::from(frame.velocities[0][0]);
    let p = sim.precision_state().unwrap().particles[0];
    assert!((p.position.x - expected).abs() < 4e-11);
    assert_eq!(sim.snapshot().positions[0][0], 8192.0);
    assert_eq!(p.position, p.unwrapped);
    let bytes = sim.engine_state().to_bytes();
    let state = EngineState::from_bytes(&bytes).unwrap();
    let mut other = start(&cfg);
    other.restore_engine_state(&state).unwrap();
    sim.step(520);
    other.step(520);
    assert_eq!(sim.precision_state(), other.precision_state());
    assert!(sim.snapshot().positions[0][0] > 8192.0);
}

#[test]
fn precision_and_layout_mismatches_are_rejected_before_mutation() {
    let cfg = parse_yaml_config(FLUID).unwrap();
    let mut sim = start(&cfg);
    let mut ordinary = CpuSimulation::new(&cfg, 42);
    let before = sim.engine_state().to_bytes();
    let mut state = sim.engine_state();
    assert!(ordinary.restore_engine_state(&state).is_err());
    assert!(sim.restore_engine_state(&ordinary.engine_state()).is_err());
    let old_len = ordinary.engine_state().to_bytes().len();
    for len in [0, old_len, old_len + 1, before.len() - 1] {
        assert!(EngineState::from_bytes(&before[..len]).is_err());
    }
    state.precise.as_mut().unwrap().particles[0].velocity.x = f64::NAN;
    assert!(sim.restore_engine_state(&state).is_err());
    assert!(EngineState::from_bytes(&state.to_bytes()).is_err());
    let bad = parse_yaml_config(include_str!(
        "../../../presets/31_constant_pressure_fluid.yml"
    ))
    .unwrap();
    assert!(sim.try_reload_config(&bad, 7).is_err());
    assert_eq!(sim.engine_state().to_bytes(), before);
}

#[test]
fn thread_count_skin_and_restart_leave_no_trace() {
    let run = |workers, skin, resume| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            let mut cfg = parse_yaml_config(MIXTURE).unwrap();
            cfg.simulation.count = 216;
            cfg.simulation.size.width = 8.0;
            cfg.simulation.neighbor_skin = skin;
            cfg.simulation.remove_drift = 3;
            let mut sim = start(&cfg);
            sim.step(7);
            if resume {
                let saved = EngineState::from_bytes(&sim.engine_state().to_bytes()).unwrap();
                sim = start(&cfg);
                sim.restore_engine_state(&saved).unwrap();
            }
            sim.step(29);
            if skin > 0.0 {
                assert!(sim.neighbor_list_builds().is_some());
            }
            assert!(sim.conserved_energy().unwrap().is_finite());
            sim.engine_state().to_bytes()
        })
    };
    let expected = run(1, 0.0, false);
    for (workers, skin) in [(1, 0.04), (2, 0.24), (4, 0.6)] {
        assert!(run(workers, skin, true) == expected);
    }
}

#[test]
fn reversible_nve_round_trip_and_momentum() {
    let mut cfg = parse_yaml_config(FLUID).unwrap();
    cfg.simulation.count = 64;
    cfg.simulation.neighbor_skin = 0.12;
    cfg.simulation.dt = 0.0005;
    let mut sim = start(&cfg);
    let initial = sim.precision_state().unwrap().clone();
    let start = sim.precision_totals().unwrap();
    sim.step(80);
    let end = sim.precision_totals().unwrap();
    for (a, b) in start.momentum.iter().zip(end.momentum) {
        assert!((a - b).abs() < 1e-12);
    }
    let mut backwards = sim.engine_state();
    for p in &mut backwards.precise.as_mut().unwrap().particles {
        p.velocity = -p.velocity;
    }
    sim.restore_engine_state(&backwards).unwrap();
    sim.step(80);
    for (a, b) in initial
        .particles
        .iter()
        .zip(&sim.precision_state().unwrap().particles)
    {
        assert!(a.position.distance(b.position) < 1e-12);
        assert!((a.velocity + b.velocity).length() < 1e-12);
    }
}

#[test]
fn all_boundaries_and_both_integrators_resume_exactly() {
    for boundary in [
        BoundaryMode::Periodic,
        BoundaryMode::SoftWall,
        BoundaryMode::Reflect,
    ] {
        for method in [IntegratorMode::Langevin, IntegratorMode::VelocityVerlet] {
            let mut cfg = parse_yaml_config(MORSE).unwrap();
            cfg.simulation.boundary = boundary;
            cfg.simulation.integrator = method;
            cfg.simulation.thermostat = ThermostatMode::Berendsen;
            cfg.simulation.target_velocity = 1.5;
            cfg.simulation.target_velocity_strength = 1.0;
            cfg.simulation.three_dimensions = false;
            cfg.simulation.count = 36;
            cfg.simulation.neighbor_skin = 0.2;
            let mut sim = start(&cfg);
            sim.step(7);
            let saved = sim.engine_state();
            sim.step(10);
            let mut next = start(&cfg);
            next.restore_engine_state(&saved).unwrap();
            next.step(10);
            assert_eq!(sim.precision_state(), next.precision_state());
            assert!(next
                .precision_state()
                .unwrap()
                .particles
                .iter()
                .all(|p| p.position.z == 0. && p.velocity.z == 0.));
        }
    }
}

#[test]
fn shifted_charge_self_energies_match_the_zero_radius_limit() {
    let raw = include_str!("../../../tools/examples/molten-salt.yml");
    for method in ["reactionField", "dampedShiftedForce"] {
        let yaml = raw
            .replace("method: ewald", &format!("method: {method}"))
            .replace("  tolerance:", "  # tolerance:");
        let cfg = parse_yaml_config(&yaml).unwrap();
        check_gradient(&cfg);
    }
}

const OSCILLATOR: &str = r"
simulation:
  count: 2
  size: { width: 24, height: 24, depth: 24 }
  minGridSize: 3
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  neighborSkin: 0.2
  maxVelocity: 100
  maxForce: 10000
particles:
  A: { mass: 1, radius: 0.3, distribution: 1 }
interactions:
  harmonic:
    A-A: { k: 2, r0: 1, cutoff: 3 }
";

fn oscillator(engine: CpuEngine, steps: u32) -> f64 {
    let mut cfg = parse_yaml_config(OSCILLATOR).unwrap();
    cfg.simulation.dt = 1.0 / steps as f32;
    let mut frame = start(&cfg).snapshot();
    // This bond crosses the periodic seam. Its extension satisfies
    // x'' = -4x, x(0) = 1/2 and x'(0) = 0 in the reduced units.
    frame.positions = vec![[23.25, 5., 0.], [0.75, 5., 0.]];
    frame.unwrapped_positions = frame.positions.clone();
    frame.velocities.fill([0.; 3]);
    let mut sim = CpuSimulation::from_snapshot_with_engine(&cfg, &frame, 42, engine).unwrap();
    sim.step(steps);
    assert_eq!(sim.step_count(), u64::from(steps));
    assert_eq!(sim.sim_time(), 1.);
    let p = sim.precision_state().unwrap().particles[0];
    let x = 24.0 - 0.5 * (1.0 + 0.5 * 2.0_f64.cos());
    let v = 0.5 * 2.0_f64.sin();
    (p.position.x - x).hypot(p.velocity.x - v)
}

#[test]
fn halving_the_step_gives_fourth_order_convergence_for_an_exact_oscillator() {
    let verlet = oscillator(CpuEngine::F64, 16);
    let fourth = oscillator(CpuEngine::Yoshida4, 16);
    let ratio = fourth / oscillator(CpuEngine::Yoshida4, 32);
    assert!((15.0..17.0).contains(&ratio), "ratio {ratio}");
    assert!(fourth < 0.03 * verlet, "fourth {fourth}, Verlet {verlet}");
}

#[test]
fn fourth_order_refuses_non_hamiltonian_settings_and_resumes_at_outer_steps() {
    let mut cfg = parse_yaml_config(FLUID).unwrap();
    cfg.simulation.neighbor_skin = 0.1;
    let make =
        |cfg: &SimulationConfig| CpuSimulation::try_new_with_engine(cfg, 42, CpuEngine::Yoshida4);
    let mut sim = make(&cfg).unwrap();
    sim.step(6);
    let bytes = sim.engine_state().to_bytes();
    sim.step(25);
    let mut resumed = make(&cfg).unwrap();
    resumed
        .restore_engine_state(&EngineState::from_bytes(&bytes).unwrap())
        .unwrap();
    resumed.step(25);
    assert_eq!(sim.precision_state(), resumed.precision_state());
    cfg.simulation.thermostat = ThermostatMode::Langevin;
    assert!(make(&cfg).is_err());
    cfg.simulation.thermostat = ThermostatMode::None;
    cfg.simulation.remove_drift = 1;
    assert!(make(&cfg).is_err());
    cfg.simulation.remove_drift = 0;
    cfg.simulation.boundary = BoundaryMode::Reflect;
    assert!(make(&cfg).is_err());
    cfg.simulation.boundary = BoundaryMode::Periodic;
    cfg.simulation.integrator = IntegratorMode::Langevin;
    assert!(make(&cfg).is_err());
}

#[test]
fn switched_and_mixed_radial_terms_pass_the_independent_check() {
    let base = MORSE.split("interactions:").next().unwrap();
    for rules in [
        "  gaussian:\n    A-A: { A: 2, sigma: 0.7, r0: 1.2, switchOn: 1.8, switchOff: 2.5 }",
        "  mie:\n    A-A: { sigma: 1, epsilon: 1.5, n: 11, m: 5, switchOn: 1.9, switchOff: 2.5 }",
        "  buckingham:\n    A-A: { A: 34, B: 3.1, C: 0.5, switchOn: 1.9, switchOff: 2.5 }",
        "  yukawa:\n    A-A: { strength: 0.3, kappa: 0.9, cutoff: 2.5 }\n  wca:\n    A-A: { sigma: 1.3, epsilon: 0.2 }"
    ] {
        let cfg = parse_yaml_config(&format!("{base}interactions:\n{rules}\n")).unwrap();
        check_gradient(&cfg);
    }
}

#[test]
fn live_parameter_edits_preserve_native_positions_and_reject_incompatible_dynamics() {
    use hive_core::RuntimeOverrides;
    let cfg = parse_yaml_config(FLUID).unwrap();
    let mut sim = CpuSimulation::try_new_with_engine(&cfg, 42, CpuEngine::Yoshida4).unwrap();
    sim.step(4);
    let before = sim.precision_state().unwrap().clone();
    let mut edit = RuntimeOverrides::default();
    edit.set_param("simulation.neighborSkin", 0.3);
    edit.set_param("particles.Ar.mass", 1.5);
    sim.update_overrides(&edit).unwrap();
    for (old, new) in before
        .particles
        .iter()
        .zip(&sim.precision_state().unwrap().particles)
    {
        assert_eq!(new.position, old.position);
        assert_eq!(new.velocity, old.velocity);
        assert_eq!(new.force, old.force);
        assert_eq!(new.mass, 1.5);
    }
    let snapshot = sim.engine_state().to_bytes();
    edit.sim.thermostat = Some(ThermostatMode::Langevin);
    assert!(sim.update_overrides(&edit).is_err());
    assert_eq!(snapshot, sim.engine_state().to_bytes());
    sim.step(1);
    assert_eq!(sim.step_count(), 5);
}
