//! A stored neighbor list must not leave a trace in the trajectory.

use hive_core::{
    parse_yaml_config, validate_config, BoundaryMode, CpuSimulation, SimulationConfig,
    ThermostatMode, ValidationLevel,
};

const LJ: &str = include_str!("../../../tools/examples/lj-fluid.yml");
const NPT: &str = include_str!("../../../presets/31_constant_pressure_fluid.yml");

const MIXTURE: &str = r#"
simulation:
  count: 300
  dT: 0.004
  conversionRate: 7
  size: { width: 21, height: 23, depth: 21 }
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 2.0
  targetVelocityStrength: 2.0
  minGridSize: 2.8
  initialCoreScale: 0.8
particles:
  A: { mass: 1.0, radius: 0.5, distribution: 1, charge: 1 }
  B: { mass: 2.5, radius: 0.5, distribution: 1, charge: -1 }
  C: { mass: 0.7, radius: 0.5, distribution: 0.5 }
interactions:
  wca:
    A-B: { sigma: 1.0, epsilon: 1.0 }
    C-C: { sigma: 0.9, epsilon: 1.0 }
  morse:
    A-A: { De: 1.5, a: 3, re: 1.1, switchOn: 2.0, switchOff: 2.6 }
  yukawa:
    A-B: { k: 1.0, kappa: 1.0, cutoff: 2.4 }
    B-B: { k: 1.0, kappa: 1.0, cutoff: 2.4 }
reactions:
  - { reactants: [A, B], products: [C, B], cutoff: 1.3, probability: 0.3 }
"#;

fn config(yaml: &str, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(yaml).expect("example");
    edit(&mut cfg);
    let errors: Vec<_> = validate_config(&cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    cfg
}

fn final_state(cfg: &SimulationConfig, steps: u32, threads: usize) -> (Vec<u8>, u64) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.expect("thread pool").install(|| {
        let mut sim = CpuSimulation::try_new(cfg, 5).expect("engine");
        sim.step(steps);
        let builds = sim.neighbor_list_builds().expect("a list is in use");
        (sim.engine_state().to_bytes(), builds)
    })
}

/// Runs `yaml` with several skins and thread counts and expects the same bits each time.
fn expect_no_trace(yaml: &str, steps: u32, edit: impl Fn(&mut SimulationConfig)) {
    let run = |skin: f32, threads| {
        let cfg = config(yaml, |c| {
            edit(c);
            c.simulation.neighbor_skin = skin;
        });
        final_state(&cfg, steps, threads)
    };
    // This skin is too short for a single step, so the list is new every time.
    let (reference, builds) = run(1e-4, 4);
    assert!(builds > u64::from(steps), "{builds} builds");
    for (skin, threads) in [(0.1, 3), (0.35, 1), (0.8, 2)] {
        let (state, builds) = run(skin, threads);
        assert!(state == reference, "skin {skin}, {threads} threads");
        if skin == 0.8 {
            assert!(builds < u64::from(steps) / 3, "{builds} builds");
        }
    }
}

#[test]
fn the_list_leaves_no_trace_in_a_fluid() {
    expect_no_trace(LJ, 120, |_| {});
}

#[test]
fn the_list_leaves_no_trace_with_compensated_drift() {
    expect_no_trace(LJ, 80, |c| c.simulation.compensated_drift = true);
}

#[test]
fn the_list_leaves_no_trace_in_two_dimensions() {
    expect_no_trace(LJ, 120, |c| {
        let s = &mut c.simulation;
        s.three_dimensions = false;
        s.initial_lattice = false;
        s.count = 200;
        s.initial_core_scale = Some(0.7);
        s.size = [18.0, 16.0, 1.0].into();
        s.target_velocity = 2.0;
    });
}

#[test]
fn the_list_leaves_no_trace_between_reflecting_walls() {
    expect_no_trace(LJ, 80, |c| c.simulation.boundary = BoundaryMode::Reflect);
}

#[test]
fn the_list_leaves_no_trace_at_constant_pressure() {
    expect_no_trace(NPT, 60, |c| c.simulation.barostat_every = 5);
}

#[test]
fn the_list_leaves_no_trace_in_mixtures_with_global_thermostats() {
    for thermostat in [
        ThermostatMode::Berendsen,
        ThermostatMode::NoseHoover,
        ThermostatMode::VelocityRescale,
    ] {
        expect_no_trace(MIXTURE, 80, |c| {
            c.reactions.clear();
            c.simulation.thermostat = thermostat;
            if thermostat == ThermostatMode::VelocityRescale {
                c.simulation.remove_drift = 3;
            }
        });
    }
}

/// The cells decide which of several possible partners reacts, and they grow with the skin. For
/// one skin the result still does not depend on the threads.
#[test]
fn reactions_repeat_for_one_skin() {
    let cfg = config(MIXTURE, |c| c.simulation.neighbor_skin = 0.4);
    let (state, builds) = final_state(&cfg, 120, 1);
    assert_eq!(final_state(&cfg, 120, 5), (state, builds));
}

#[test]
fn a_restored_run_continues_with_the_same_bits() {
    for yaml in [LJ, NPT, MIXTURE] {
        let cfg = config(yaml, |c| {
            c.simulation.neighbor_skin = 0.4;
            c.simulation.compensated_drift = yaml == LJ;
        });
        let mut whole = CpuSimulation::try_new(&cfg, 9).unwrap();
        whole.step(73);
        let saved = whole.engine_state();
        whole.step(90);
        let mut resumed = CpuSimulation::try_new(&cfg, 9).unwrap();
        resumed.restore_engine_state(&saved).unwrap();
        assert_eq!(resumed.engine_state().to_bytes(), saved.to_bytes());
        resumed.step(90);
        assert!(resumed.engine_state().to_bytes() == whole.engine_state().to_bytes());
    }
}

/// The list and the cell search of earlier versions see the same pairs.
#[test]
fn first_forces_agree_with_the_cell_search() {
    for yaml in [LJ, NPT, MIXTURE] {
        let sorted = |skin| {
            let cfg = config(yaml, |c| c.simulation.neighbor_skin = skin);
            let mut sim = CpuSimulation::try_new(&cfg, 3).unwrap();
            // Move away from a perfect lattice, whose forces vanish.
            sim.step(if skin > 0.0 { 0 } else { 40 });
            sim
        };
        let cells = sorted(0.0);
        let mut listed = sorted(0.5);
        listed.restore_engine_state(&cells.engine_state()).unwrap();
        let mut overrides = hive_core::RuntimeOverrides::default();
        overrides.set_param("simulation.neighborSkin", 0.3);
        listed.update_overrides(&overrides).unwrap();
        let by_id = |sim: &CpuSimulation| {
            let mut p = sim.engine_state().particles;
            p.sort_by_key(|p| p.orig_id());
            p
        };
        let scale = by_id(&cells)
            .iter()
            .flat_map(|p| p.force_pot)
            .fold(0.0f32, |a, b| a.max(b.abs()));
        for (a, b) in by_id(&cells).iter().zip(by_id(&listed)) {
            assert_eq!(a.pos_radius, b.pos_radius);
            for (x, y) in a.force_pot.iter().zip(b.force_pot) {
                assert!((x - y).abs() < 3e-6 * scale, "{x} and {y} of {scale}");
            }
        }
        let (a, b) = (cells.stats(), listed.stats());
        assert!((a.sum_pe - b.sum_pe).abs() < 2e-5 * a.sum_pe.abs().max(1.0));
        assert!((a.sum_virial - b.sum_virial).abs() < 2e-5 * a.sum_virial.abs().max(scale));
    }
}

#[test]
fn the_pressure_tensor_agrees_with_the_cell_search_and_ignores_the_list() {
    for yaml in [LJ, NPT, MIXTURE] {
        let mut cells = CpuSimulation::try_new(&config(yaml, |_| {}), 3).unwrap();
        cells.step(40);
        let state = cells.engine_state();
        let listed = |skin, steps| {
            let cfg = config(yaml, |c| {
                c.simulation.neighbor_skin = skin;
                c.reactions.clear();
            });
            let mut sim = CpuSimulation::try_new(&cfg, 3).unwrap();
            sim.restore_engine_state(&state).unwrap();
            sim.step(steps);
            (sim.pressure_tensor().0, sim.snapshot())
        };
        let (reference, frame) = (cells.pressure_tensor().0, listed(0.3, 0).1);
        assert!(frame.orig_ids.is_sorted());
        let scale = reference.iter().fold(0.1f64, |a, b| a.max(b.abs()));
        for (a, b) in reference.iter().zip(listed(0.3, 0).0) {
            assert!((a - b).abs() < 2e-5 * scale, "{a} and {b}");
        }
        let ((a, x), (b, y)) = (listed(0.2, 25), listed(0.7, 25));
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        assert_eq!(x.positions, y.positions);
    }
}

#[test]
fn unsupported_models_are_refused() {
    let refused = |yaml: &str, skin: f32| {
        let mut cfg = parse_yaml_config(yaml).unwrap();
        cfg.simulation.neighbor_skin = skin;
        let errors = validate_config(&cfg)
            .into_iter()
            .filter(|m| m.level == ValidationLevel::Error && m.message.contains("neighborSkin"))
            .count();
        errors > 0
    };
    let silicon = include_str!("../../../presets/12_silicon_cycle.yml");
    let tersoff = include_str!("../../../presets/05_tersoff_covalent.yml");
    let unbounded = include_str!("../../../presets/01_morse_liquids.yml");
    for yaml in [silicon, tersoff, unbounded] {
        assert!(refused(yaml, 0.3));
        assert!(!refused(yaml, 0.0));
        let mut cfg = parse_yaml_config(yaml).unwrap();
        cfg.simulation.neighbor_skin = 0.3;
        assert!(CpuSimulation::try_new(&cfg, 1).is_err());
    }
    assert!(refused(LJ, -0.1) && refused(LJ, f32::NAN) && !refused(LJ, 0.3));
}

#[test]
fn the_setting_survives_a_round_trip_and_stays_out_of_other_files() {
    let cfg = config(LJ, |c| c.simulation.neighbor_skin = 0.35);
    let text = hive_core::serialize_yaml_config(&cfg).unwrap();
    assert_eq!(
        parse_yaml_config(&text).unwrap().simulation.neighbor_skin,
        0.35
    );
    let tagged = LJ.replace(
        "minGridSize: 2.5",
        "minGridSize: 2.5\n  neighborSkin: !param;min=0;max=1 0",
    );
    let tagged = hive_core::serialize_yaml_config(&parse_yaml_config(&tagged).unwrap()).unwrap();
    assert_eq!(parse_yaml_config(&tagged).unwrap().live_params.len(), 1);
    let plain = hive_core::serialize_yaml_config(&config(LJ, |_| {})).unwrap();
    assert!(!plain.to_lowercase().contains("skin"));
}
