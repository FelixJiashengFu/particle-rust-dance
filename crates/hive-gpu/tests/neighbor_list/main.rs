//! The stored neighbor list of the GPU engine must leave no trace in a trajectory.

mod extremes;
mod features;
mod invariance;
mod parity;
mod transitions;

use hive_core::{
    ensure_valid_config, parse_yaml_config, IntegratorMode, SimulationConfig, ThermostatMode,
};
use hive_gpu::GpuSimulation;

pub const LJ: &str = include_str!("../../../../tools/examples/lj-fluid.yml");
pub const NPT: &str = include_str!("../../../../presets/31_constant_pressure_fluid.yml");

/// Four radial potentials between three species, one of which does not interact with another.
pub const MIXTURE: &str = r#"
simulation:
  count: 900
  dT: 0.004
  conversionRate: 7
  threeDimensions: true
  size: { width: 13, height: 12, depth: 14 }
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 2.0
  targetVelocityStrength: 2.0
  initTemperature: 1.0
  minGridSize: 2.8
  initialCoreScale: 0.8
particles:
  A: { color: "ff0000", mass: 1.0, radius: 0.5, distribution: 1, charge: 1 }
  B: { color: "00ff00", mass: 2.5, radius: 0.5, distribution: 1, charge: -1 }
  C: { color: "0000ff", mass: 0.7, radius: 0.5, distribution: 0.5 }
interactions:
  wca:
    A-B: { sigma: 1.0, epsilon: 1.0 }
    C-C: { sigma: 0.9, epsilon: 1.0 }
  morse:
    A-A: { De: 1.5, a: 3, re: 1.1, switchOn: 2.0, switchOff: 2.6 }
  yukawa:
    A-B: { k: 1.0, kappa: 1.0, cutoff: 2.4 }
    B-B: { k: 1.0, kappa: 1.0, cutoff: 2.4 }
"#;

/// Appended to [`MIXTURE`]: every kind of force that acts on single particles.
pub const FIELDS: &str = r#"
  gravity:
    B: { force: -0.4 }
  electric_field:
    global: { ex: 0.3, ey: 0.1, ez: 0.0 }
  magnetic_field:
    global: { bx: 0.2, by: 0.0, bz: 1.5 }
  vortex:
    A: { strength: 0.3 }
  harmonic_trap:
    C: { k: 0.4 }
"#;

/// Neighbors swap their species. Other products could appear on top of a particle that they repel,
/// and the fast fragments would need a new list in every step.
const REACTIONS: &str = r#"
particles: { A: {}, B: {} }
reactions:
  - { reactants: [A, B], products: [B, A], cutoff: 1.5, probability: 0.1 }
"#;

pub fn config(yaml: &str, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(yaml).expect("yaml");
    edit(&mut cfg);
    ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

pub fn parse_reactions() -> Vec<hive_core::ReactionDef> {
    parse_yaml_config(REACTIONS).expect("yaml").reactions
}

/// Turns the Langevin fluid into one that keeps its energy and momentum.
pub fn constant_energy(cfg: &mut SimulationConfig) {
    let s = &mut cfg.simulation;
    s.integrator = IntegratorMode::VelocityVerlet;
    s.thermostat = ThermostatMode::None;
    s.init_temperature = Some(1.0);
}

pub fn with_skin(cfg: &SimulationConfig, skin: f32) -> SimulationConfig {
    let mut cfg = cfg.clone();
    cfg.simulation.neighbor_skin = skin;
    ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

pub fn engine(cfg: &SimulationConfig) -> GpuSimulation {
    GpuSimulation::new_headless(cfg, 5).expect("engine")
}

/// Everything the next step depends on.
pub fn state(sim: &GpuSimulation) -> Vec<u8> {
    sim.engine_state().expect("state").to_bytes()
}

pub fn builds(sim: &GpuSimulation) -> u64 {
    let info = sim.neighbor_list().expect("counters");
    info.expect("a list is in use").builds
}
