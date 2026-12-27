//! Electrostatics along a trajectory: conservation, repeatability and changes of the settings.

use hive_core::{
    parse_yaml_config, validate_config, BarostatMode, CpuSimulation, EngineState, IntegratorMode,
    RuntimeOverrides, SimulationConfig, ThermostatMode, ValidationLevel,
};

use crate::common::{energy, forces, rms_difference};

const SALT: &str = include_str!("../../../../tools/examples/molten-salt.yml");
const PLANE: &str = include_str!("../../../../tools/examples/planar-ions.yml");

/// An example with fewer ions at the same density.
fn salt(yaml: &str, cells: u32, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut config = parse_yaml_config(yaml).expect("example");
    let s = &mut config.simulation;
    let cell = s.initial_cell.as_mut().expect("a crystal");
    let factor = cells as f32 / cell.repeat[0] as f32;
    cell.repeat = [cells, cells, if s.three_dimensions { cells } else { 1 }];
    s.count = cells * cells * cell.repeat[2] * cell.sites.len() as u32;
    s.size = s.size.scaled(factor, true);
    s.min_grid_size = 0.49 * s.size.width;
    if let Some(e) = &mut config.electrostatics {
        e.cutoff = 0.48 * s.size.width;
    }
    edit(&mut config);
    let errors: Vec<_> = validate_config(&config)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    config
}

/// Forces and energy of the current positions, evaluated by a new engine.
fn fresh(sim: &CpuSimulation) -> CpuSimulation {
    CpuSimulation::from_snapshot(sim.config(), &sim.snapshot(), 1).expect("engine")
}

#[test]
fn the_examples_are_valid_and_neutral() {
    for (yaml, vectors) in [(SALT, 1e2..2e4), (PLANE, 1e2..2e4)] {
        let config = parse_yaml_config(yaml).expect("example");
        let messages = validate_config(&config);
        let loud = messages.iter().any(|m| m.level != ValidationLevel::Info);
        assert!(!loud, "{messages:?}");
        let plan = hive_core::electrostatics::EwaldPlan::for_config(&config)
            .expect("valid settings")
            .expect("an Ewald sum");
        let count = plan.vectors().len() as f64;
        assert!(vectors.contains(&count), "{count} wave vectors");
    }
}

#[test]
fn a_melt_conserves_its_energy_and_momentum() {
    for yaml in [SALT, PLANE] {
        let cells = if yaml == SALT { 2 } else { 4 };
        let melt = |config: &mut SimulationConfig| {
            let s = &mut config.simulation;
            s.integrator = IntegratorMode::VelocityVerlet;
            s.thermostat = ThermostatMode::None;
            s.init_temperature = Some(2.0);
        };
        let mut sim = CpuSimulation::new(&salt(yaml, cells, melt), 3);
        let total = |sim: &CpuSimulation| {
            let stats = sim.stats();
            f64::from(stats.sum_ke) + f64::from(stats.sum_pe)
        };
        sim.step(100);
        let n = f64::from(sim.particle_count());
        let start = total(&sim);
        let mut worst = 0.0f64;
        for _ in 0..20 {
            sim.step(20);
            worst = worst.max((total(&sim) - start).abs() / n);
        }
        // The potential energy is about -30 per ion in units of kT.
        assert!(worst < 6e-3, "energy changed by {worst} kT per ion");
        let momentum = sim.snapshot().velocities.iter().fold([0.0; 3], |sum, v| {
            std::array::from_fn(|k| sum[k] + f64::from(v[k]) / n)
        });
        let start = CpuSimulation::new(sim.base_config(), 3).snapshot();
        let initial = start.velocities.iter().fold([0.0; 3], |sum, v| {
            std::array::from_fn(|k| sum[k] + f64::from(v[k]) / n)
        });
        for (now, then) in momentum.iter().zip(initial) {
            // The approximate reciprocal forces of a pair do not depend on the other ions, so
            // that action equals reaction up to rounding.
            assert!((now - then).abs() < 2e-5, "momentum {then} became {now}");
        }
    }
}

fn state(config: &SimulationConfig, steps: u32, threads: usize) -> Vec<u8> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.expect("thread pool").install(|| {
        let mut sim = CpuSimulation::try_new(config, 5).expect("engine");
        sim.step(steps);
        sim.engine_state().to_bytes()
    })
}

#[test]
fn the_bits_depend_neither_on_threads_nor_on_the_neighbor_list() {
    for yaml in [SALT, PLANE] {
        let cells = if yaml == SALT { 3 } else { 8 };
        let config = salt(yaml, cells, |_| {});
        let reference = state(&config, 12, 1);
        for threads in [2, 5, 8] {
            assert!(
                state(&config, 12, threads) == reference,
                "{threads} threads"
            );
        }
        let listed = |skin: f32, threads| {
            let config = salt(yaml, cells, |c| c.simulation.neighbor_skin = skin);
            state(&config, 25, threads)
        };
        let reference = listed(1e-4, 3);
        for (skin, threads) in [(0.2, 1), (0.4, 8)] {
            assert!(listed(skin, threads) == reference, "skin {skin}");
        }
    }
}

#[test]
fn volume_moves_keep_the_wave_vectors_and_repeat_after_a_restart() {
    let config = salt(SALT, 2, |c| {
        c.simulation.barostat = BarostatMode::CellRescale;
        c.simulation.barostat_every = 2;
        c.simulation.target_pressure = 4.0;
        c.simulation.compressibility = 3.0;
        c.simulation.min_grid_size = 2.0;
        c.electrostatics.as_mut().expect("block").cutoff = 1.6;
    });
    let mut sim = CpuSimulation::new(&config, 9);
    sim.step(31);
    let counts = sim.barostat_counts();
    assert!(
        counts.accepted > 2 && counts.accepted < counts.attempted,
        "{counts:?}"
    );
    let saved = EngineState::from_bytes(&sim.engine_state().to_bytes()).expect("state");
    assert_ne!(saved.box_size, config.simulation.size);
    let mut resumed = CpuSimulation::new(&config, 9);
    resumed.restore_engine_state(&saved).expect("restore");
    sim.step(40);
    resumed.step(40);
    assert!(sim.engine_state().to_bytes() == resumed.engine_state().to_bytes());
    assert_eq!(sim.pressure_tensor(), resumed.pressure_tensor());

    // The energy that decided about the moves is the one of the live box.
    let other = fresh(&sim);
    let scale = f64::from(sim.particle_count());
    assert!((energy(&sim) - energy(&other)).abs() / scale < 3e-3);
}

#[test]
fn changed_charges_and_settings_take_effect_at_once() {
    let mut sim = CpuSimulation::new(&salt(SALT, 2, |_| {}), 4);
    sim.step(20);
    for (path, value) in [
        ("particles.Cation.charge", 1.5),
        ("electrostatics.constant", 12.0),
        ("electrostatics.cutoff", 1.9),
        ("electrostatics.alpha", 2.2),
        ("particles.Anion.charge", 0.0),
    ] {
        let before = energy(&sim);
        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert(path.into(), value);
        sim.update_overrides(&overrides).expect("valid override");
        assert_eq!(sim.config().get_param_by_path(path), Some(value));
        let other = fresh(&sim);
        assert!((energy(&sim) - energy(&other)).abs() < 2e-3, "{path}");
        assert!(
            rms_difference(&forces(&sim), &forces(&other)) < 1e-4,
            "{path}"
        );
        let change = (energy(&sim) - before).abs();
        let exact = path.starts_with("particles") || path.ends_with("constant");
        assert!(!exact || change > 1.0, "{path} changed nothing");
    }
}

#[test]
fn reactions_that_change_charges_refresh_the_far_field() {
    let config = salt(SALT, 2, |c| {
        let rules = "simulation: { count: 1 }
particles: { Cation: {}, Anion: {}, Atom: {} }
interactions:
  wca:
    Atom-Atom: { sigma: 1, epsilon: 1 }
    Atom-Cation: { sigma: 1, epsilon: 1 }
    Atom-Anion: { sigma: 1, epsilon: 1 }
reactions:
  - { reactants: [Cation, Anion], products: [Atom, Atom], cutoff: 1.4, probability: 0.2 }";
        let extra = parse_yaml_config(rules).expect("rules");
        c.particles.push(extra.particles[2].clone());
        c.particles[2].def.distribution = 0.0;
        c.pairwise.extend(extra.pairwise);
        c.reactions = extra.reactions;
        c.simulation.conversion_rate = 5;
    });
    let mut sim = CpuSimulation::new(&config, 4);
    let atoms = |sim: &CpuSimulation| sim.snapshot().types.iter().filter(|&&t| t == 2).count();
    sim.step(5);
    let first = atoms(&sim);
    assert!(first > 0 && first < sim.particle_count() as usize);
    let other = fresh(&sim);
    assert!((energy(&sim) - energy(&other)).abs() < 2e-3);
    assert!(rms_difference(&forces(&sim), &forces(&other)) < 1e-3);
}

#[test]
fn minimization_follows_the_forces_downhill() {
    let mut sim = CpuSimulation::new(&salt(SALT, 2, |_| {}), 8);
    sim.step(100);
    let mut config = sim.config().clone();
    config.simulation.integrator = IntegratorMode::Minimize;
    let mut sim = CpuSimulation::from_snapshot(&config, &sim.snapshot(), 1).expect("engine");
    let zero = vec![[0.0; 3]; sim.particle_count() as usize];
    let slope = |sim: &CpuSimulation| rms_difference(&forces(sim), &zero);
    let (mut last, start) = (energy(&sim), slope(&sim));
    for _ in 0..6 {
        sim.step(30);
        let next = energy(&sim);
        assert!(next < last, "{last} became {next}");
        last = next;
    }
    assert!(slope(&sim) < 0.3 * start, "{start} became {}", slope(&sim));
}
