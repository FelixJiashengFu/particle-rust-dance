//! The files in tools/examples/metals, which use Angstrom, eV and ps.
use hive_core::force_check::{check, Outcome, Settings};
use hive_core::{parse_yaml_config, validate_config, CpuSimulation, SimulationConfig};

const COPPER: &str = include_str!("../../../../tools/examples/metals/copper.yml");
const ALLOY: &str = include_str!("../../../../tools/examples/metals/copper-nickel.yml");
const MELTING: &str = include_str!("../../../../tools/examples/metals/copper-melting.yml");
const BOLTZMANN: f64 = 8.617_333e-5;

fn load(yaml: &str) -> SimulationConfig {
    let cfg = parse_yaml_config(yaml).unwrap();
    let messages = validate_config(&cfg);
    assert!(messages.is_empty(), "{messages:?}");
    cfg
}

#[test]
fn every_metal_example_passes_the_force_check() {
    for yaml in [COPPER, ALLOY, MELTING] {
        let cfg = load(yaml);
        let mut sim = CpuSimulation::new(&cfg, 1);
        sim.step(20);
        let settings = Settings {
            sample: 3,
            ..Settings::default()
        };
        let (snap, stress) = (sim.snapshot(), sim.pressure_tensor());
        let report = check(sim.config(), &snap, &sim.stats(), Some(stress), settings).unwrap();
        assert_eq!(report.outcome, Outcome::Pass, "{}: {report:#?}", cfg.name);
        assert_eq!((report.near_force_cap, report.near_velocity_cap), (0, 0));
    }
}

/// The units in the comments of the file: 3.47 eV per atom, 300 K, and a frequency of the crystal
/// that belongs to picoseconds.
#[test]
fn the_copper_example_has_the_stated_units() {
    let mut cfg = load(COPPER);
    let mut cold = cfg.clone();
    cold.simulation.init_temperature = None;
    let rest = CpuSimulation::new(&cold, 1);
    let per_atom = f64::from(rest.stats().sum_pe) / 500.0;
    assert!((per_atom + 3.467).abs() < 1e-3, "{per_atom}");

    let target = f64::from(cfg.simulation.target_velocity) / 3.0 / BOLTZMANN;
    assert!((target - 300.0).abs() < 0.1, "{target}");
    let start = f64::from(cfg.simulation.init_temperature.unwrap()) / BOLTZMANN;
    assert!((start - 600.0).abs() < 0.1, "{start}");
    let mass = f64::from(cfg.particles[0].def.mass) * 9648.533;
    assert!((mass - 63.546).abs() < 1e-3, "{mass}");

    // The kinetic energy oscillates between the start at 600 K and the potential energy. Half a
    // period of the lattice takes less than 0.2 ps, the Debye temperature of copper being 343 K.
    cfg.simulation.langevin_gamma = 0.0;
    cfg.simulation.barostat = hive_core::BarostatMode::None;
    let mut sim = CpuSimulation::new(&cfg, 1);
    let kelvin = |sim: &CpuSimulation| f64::from(sim.stats().sum_ke) / 750.0 / BOLTZMANN;
    assert!((kelvin(&sim) - 600.0).abs() < 45.0, "{}", kelvin(&sim));
    sim.step(100);
    assert!((220.0..380.0).contains(&kelvin(&sim)), "{}", kelvin(&sim));
}

#[test]
fn the_alloy_example_has_equal_parts_and_mixed_parameters() {
    let cfg = load(ALLOY);
    let sim = CpuSimulation::new(&cfg, 1);
    let nickel = sim.snapshot().types.iter().filter(|&&t| t == 1).count();
    assert_eq!(nickel, 250);
    let [epsilon, a, n, m] = cfg.to_gpu_pair_table()[1].tersoff_a;
    assert!((epsilon - 0.013946).abs() < 1e-6 && (a - 3.56472).abs() < 1e-5);
    assert_eq!([n, m], [9.0, 6.0]);
}
