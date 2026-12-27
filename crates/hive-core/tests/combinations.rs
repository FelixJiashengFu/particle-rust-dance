//! Electrostatics, metals, velocity rescaling, FIRE, the barostat and the neighbor list in one run.
//! Each of them has tests of its own. These cover the cases where two of them meet.

use hive_core::{
    parse_yaml_config, validate_config, BarostatMode, CpuSimulation, EngineState, IntegratorMode,
    SimulationConfig, ThermostatMode, ValidationLevel,
};

const SALT: &str = include_str!("../../../tools/examples/molten-salt.yml");
const COPPER: &str = include_str!("../../../tools/examples/metals/copper.yml");
const ALLOY: &str = include_str!("../../../tools/examples/metals/copper-nickel.yml");

const CHARGED: &str = r#"
electrostatics: { method: ewald, constant: 14.4, cutoff: 8.4, tolerance: 1.0e-3 }
"#;

fn messages(cfg: &SimulationConfig, level: ValidationLevel) -> Vec<String> {
    let all = validate_config(cfg).into_iter();
    all.filter(|m| m.level == level)
        .map(|m| m.message)
        .collect()
}

fn config(yaml: &str, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(yaml).expect("example");
    edit(&mut cfg);
    assert_eq!(messages(&cfg, ValidationLevel::Error), [""; 0]);
    cfg
}

fn rescaled(c: &mut SimulationConfig) {
    let s = &mut c.simulation;
    s.integrator = IntegratorMode::VelocityVerlet;
    s.thermostat = ThermostatMode::VelocityRescale;
    s.thermostat_tau = 0.1;
    s.remove_drift = 3;
}

fn searching(c: &mut SimulationConfig) {
    let s = &mut c.simulation;
    s.barostat = BarostatMode::None;
    s.integrator = IntegratorMode::Fire;
    s.thermostat = ThermostatMode::None;
    s.force_tolerance = Some(1e-3);
    s.initial_cell = None;
    s.initial_core_scale = Some(0.7);
}

fn pressed_salt() -> SimulationConfig {
    config(SALT, |c| {
        rescaled(c);
        let s = &mut c.simulation;
        s.barostat = BarostatMode::CellRescale;
        s.target_pressure = 5.0;
        s.barostat_tau = 0.2;
        s.barostat_every = 5;
    })
}

fn charged_alloy() -> SimulationConfig {
    config(&format!("{ALLOY}{CHARGED}"), |c| {
        c.simulation.barostat = BarostatMode::None;
        c.particles[0].def.charge = 0.3;
        c.particles[1].def.charge = -0.3;
    })
}

fn systems() -> Vec<(&'static str, SimulationConfig)> {
    vec![
        ("salt at constant pressure", pressed_salt()),
        ("charged alloy", charged_alloy()),
        ("rescaled copper", config(COPPER, rescaled)),
        ("search in a salt", config(SALT, searching)),
        ("search in copper", config(COPPER, searching)),
    ]
}

fn run(cfg: &SimulationConfig, skin: f32, threads: usize, steps: u32) -> CpuSimulation {
    let mut cfg = cfg.clone();
    cfg.simulation.neighbor_skin = skin;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.expect("thread pool").install(|| {
        let mut sim = CpuSimulation::try_new(&cfg, 5).expect("engine");
        sim.step(steps);
        sim
    })
}

#[test]
fn the_list_leaves_no_trace_in_combined_runs() {
    for (name, cfg) in systems() {
        let state = |skin, threads| {
            let sim = run(&cfg, skin, threads, 40);
            let builds = sim.neighbor_list_builds().expect("a list is in use");
            (sim.engine_state().to_bytes(), builds)
        };
        let (reference, always) = state(1e-3, 4);
        for (skin, threads) in [(0.15, 3), (0.4, 1)] {
            let (bits, builds) = state(skin, threads);
            assert!(bits == reference, "{name}: skin {skin}");
            assert!(builds < always, "{name}: {builds} of {always}");
        }
    }
}

#[test]
fn combined_runs_continue_from_a_saved_state() {
    for (name, cfg) in systems() {
        let mut whole = run(&cfg, 0.3, 3, 23);
        let saved = whole.engine_state().to_bytes();
        whole.step(20);
        let mut resumed = run(&cfg, 0.3, 2, 2);
        let state = EngineState::from_bytes(&saved).expect("round trip");
        resumed.restore_engine_state(&state).expect("restore");
        resumed.step(20);
        assert!(
            resumed.engine_state().to_bytes() == whole.engine_state().to_bytes(),
            "{name}"
        );
    }
}

/// The books hold for the reciprocal energy and for accepted volume moves.
#[test]
fn the_effective_energy_of_a_salt_at_constant_pressure_is_conserved() {
    let mut cfg = pressed_salt();
    cfg.simulation.neighbor_skin = 0.3;
    cfg.simulation.dt = 0.001;
    let mut sim = CpuSimulation::try_new(&cfg, 5).expect("engine");
    sim.step(100);
    let n = f64::from(sim.particle_count());
    let start = sim.conserved_energy().expect("booked");
    let exchanged = sim.energy_exchange().expect("booked").total();
    sim.step(600);
    let change = (sim.conserved_energy().expect("booked") - start) / n;
    let given = (sim.energy_exchange().expect("booked").total() - exchanged) / n;
    assert!(
        sim.barostat_counts().accepted > 50,
        "{:?}",
        sim.barostat_counts()
    );
    assert!(change.abs() < 3e-3, "{change} with {given} exchanged");
}

#[test]
fn searches_end_in_salts_and_metals() {
    for (name, yaml, tolerance) in [("salt", SALT, 0.05), ("copper", COPPER, 0.01)] {
        let cfg = config(yaml, |c| {
            searching(c);
            c.simulation.force_tolerance = Some(tolerance);
            c.simulation.neighbor_skin = 0.3;
        });
        let mut sim = CpuSimulation::try_new(&cfg, 5).expect("engine");
        let start = sim.stats().sum_pe;
        sim.step(4000);
        let result = sim.minimization().expect("a search");
        assert!(
            result.max_force <= f64::from(tolerance),
            "{name}: {result:?}"
        );
        assert!(sim.stats().sum_pe < start, "{name}");
    }
}

/// Neither a needless warning for a sound combination nor silence for a wrong one.
#[test]
fn combinations_are_judged_by_the_validation() {
    let warnings = |cfg: &SimulationConfig| messages(cfg, ValidationLevel::Warning);
    assert_eq!(warnings(&pressed_salt()), [""; 0]);
    assert_eq!(warnings(&config(COPPER, rescaled)), [""; 0]);
    let mut listed = charged_alloy();
    listed.simulation.neighbor_skin = 0.3;
    assert_eq!(warnings(&listed), [""; 0]);

    let refused = |cfg: &SimulationConfig, word: &str| {
        let errors = messages(cfg, ValidationLevel::Error);
        assert!(
            errors.iter().any(|m| m.contains(word)),
            "{word}: {errors:?}"
        );
        assert!(CpuSimulation::try_new(cfg, 1).is_err(), "{word}");
    };
    let mut search = pressed_salt();
    search.simulation.integrator = IntegratorMode::Fire;
    refused(&search, "removeDrift");
    search.simulation.remove_drift = 0;
    refused(&search, "barostat");
    // The cutoff of the electrostatics counts like that of any other pair force.
    let mut short = config(SALT, |c| c.simulation.neighbor_skin = 0.3);
    short.simulation.min_grid_size = 2.5;
    refused(&short, "cutoff");
}
