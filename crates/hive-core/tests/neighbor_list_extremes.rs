//! Models that ask much of the stored neighbor list and of its integer sums.

use hive_core::{parse_yaml_config, CpuSimulation, SimulationConfig};

const LJ: &str = include_str!("../../../tools/examples/lj-fluid.yml");

/// Particles in the order of their numbers after 40 steps without a list, which also bring them
/// away from the lattice.
fn start(cfg: &SimulationConfig) -> hive_core::EngineState {
    let mut cfg = cfg.clone();
    cfg.simulation.neighbor_skin = 0.0;
    let mut sim = CpuSimulation::try_new(&cfg, 3).expect("engine");
    sim.step(40);
    sim.engine_state()
}

fn listed(cfg: &SimulationConfig, skin: f32, state: &hive_core::EngineState) -> CpuSimulation {
    let mut cfg = cfg.clone();
    cfg.simulation.neighbor_skin = skin;
    CpuSimulation::from_particles(&cfg, state.particles.clone(), state.aux.clone(), 3)
}

/// Largest difference of the forces from those of the cell search, in units of the largest force.
fn force_error(cfg: &SimulationConfig, state: &hive_core::EngineState) -> f32 {
    let sorted = |skin| {
        let mut p = listed(cfg, skin, state).engine_state().particles;
        p.sort_by_key(|p| p.orig_id());
        p
    };
    let (cells, list) = (sorted(0.0), sorted(0.3));
    let pairs = || cells.iter().zip(&list);
    let largest = cells.iter().flat_map(|p| p.force_pot).map(f32::abs);
    let errors = pairs().flat_map(|(a, b)| [0, 1, 2, 3].map(|k| a.force_pot[k] - b.force_pot[k]));
    errors.map(f32::abs).fold(0.0, f32::max) / largest.fold(0.0, f32::max)
}

/// `threeDimensions: false` leaves the third coordinate out of every distance, also in the frame
/// that a run starts from.
#[test]
fn a_buckled_layer_has_all_its_pairs_in_two_dimensions() {
    let mut cfg = parse_yaml_config(LJ).expect("example");
    let s = &mut cfg.simulation;
    s.three_dimensions = false;
    s.initial_lattice = false;
    s.count = 200;
    s.initial_core_scale = Some(0.7);
    s.size = [18.0, 16.0, 1.0].into();
    let mut state = start(&cfg);
    for p in &mut state.particles {
        p.pos_radius[2] = (p.orig_id() % 5) as f32 * 0.8;
    }
    assert!(force_error(&cfg, &state) < 3e-6);
    let after = |skin| {
        let mut sim = listed(&cfg, skin, &state);
        sim.step(30);
        sim.engine_state().to_bytes()
    };
    let reference = after(1e-4);
    assert!(after(0.3) == reference && after(0.7) == reference);
}

/// Neither small energies nor a force limit that is meant to be out of the way cost digits.
#[test]
fn forces_keep_their_digits_in_any_units() {
    for (epsilon, max_force) in [(1.0, 1e12), (1e-3, 1e9), (1e-6, 1e5), (1e-10, 1e5)] {
        let state = start(&parse_yaml_config(LJ).expect("example"));
        let text = LJ.replace("epsilon: 1.0", &format!("epsilon: {epsilon:?}"));
        let mut cfg = parse_yaml_config(&text).expect("example");
        cfg.simulation.max_force = max_force;
        let error = force_error(&cfg, &state);
        assert!(error < 3e-6, "{epsilon} {max_force}: {error}");
    }
}

/// Half way to the cutoff the repulsion of a Born-Mayer pair can be gone, and the forces between
/// neighbors are still those of the model.
#[test]
fn a_repulsion_much_shorter_than_its_cutoff_is_not_capped() {
    let (rules, _) = LJ.split_once("interactions:").expect("rules");
    let pair = "A: 442413.4, B: 13.0, C: 0.0, r_min: 0.2, switchOn: 4.2, switchOff: 4.5";
    let text = format!("{rules}interactions: {{ buckingham: {{ Ar-Ar: {{ {pair} }} }} }}");
    let mut cfg = parse_yaml_config(&text).expect("rules");
    let s = &mut cfg.simulation;
    s.count = 512;
    s.size = [10.0; 3].into();
    s.min_grid_size = 4.5;
    s.dt = 0.002;
    let state = start(&cfg);
    for max_force in [1e5, 1e12] {
        cfg.simulation.max_force = max_force;
        let error = force_error(&cfg, &state);
        assert!(error < 3e-6, "{max_force}: {error}");
    }
}

/// Overlapping particles push each other apart with equal strength, whatever `maxForce` allows.
#[test]
fn overlapping_particles_keep_the_momentum() {
    for max_force in [1e9, 1e12, 1e30] {
        let mut cfg = parse_yaml_config(LJ).expect("example");
        cfg.simulation.max_force = max_force;
        cfg.simulation.thermostat = hive_core::ThermostatMode::None;
        let mut state = start(&parse_yaml_config(LJ).expect("example"));
        for (p, x) in state.particles.iter_mut().zip([3.0, 3.1]) {
            p.pos_radius[..3].copy_from_slice(&[x, 3.0, 3.0]);
        }
        let sim = listed(&cfg, 0.3, &state);
        let frame = sim.snapshot();
        let force = |id: usize| f64::from(frame.forces[id][0]);
        let id = |k: usize| state.particles[k].orig_id() as usize;
        assert!(force(id(0)) < -1e4 && force(id(1)) > 1e4);
        let sum: f64 = frame.forces.iter().map(|f| f64::from(f[0])).sum();
        assert!(sum.abs() < 1e-5 * force(id(1)), "{max_force}: {sum}");
    }
}

/// Files of other programs can repeat particle numbers.
#[test]
fn repeated_numbers_leave_no_trace_of_the_list_either() {
    let cfg = parse_yaml_config(LJ).expect("example");
    let mut state = start(&cfg);
    for p in &mut state.particles {
        p.meta[1] /= 4;
    }
    let after = |skin| {
        let mut sim = listed(&cfg, skin, &state);
        sim.step(200);
        sim.engine_state().to_bytes()
    };
    let reference = after(1e-4);
    assert!(after(0.2) == reference && after(0.7) == reference);
}
