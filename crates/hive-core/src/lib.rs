#![cfg_attr(test, allow(clippy::too_many_lines))]

pub mod barostat;
pub mod config;
pub mod cpu_sim;
pub mod crystal;
pub mod dynamics;
pub mod electrostatics;
pub mod fire;
pub mod force_check;
pub mod gpu_flags;
pub mod gpu_types;
pub mod init;
pub mod neighbor_range;
pub mod potentials;
pub mod presets;
pub mod state;
pub mod stress;
pub mod yaml_compat;

pub use barostat::BarostatCounts;
pub use config::{
    should_run_reactions, AnnealStage, BarostatMode, BondRule, BondStyle, BoundaryMode, BoxSize,
    CellSite, ConversionDef, Electrostatics, ElectrostaticsMethod, ForceKind, IndividualForceRule,
    InitialCell, IntegratorMode, LiveParamSpec, PairwiseForceRule, ParticleDef, ReactionDef,
    ResolvedBondRule, RuntimeOverrides, SimSettings, SimSettingsOverrides, SimulationConfig,
    SpeciesSpec, ThermostatMode, ThreeBodyForceRule, MAX_GRID_CELLS, MAX_PARTICLE_COUNT,
    MAX_PASSES_PER_FRAME, MAX_SPECIES_COUNT,
};
pub use cpu_sim::{BrushMode, BrushState, CpuEngine, CpuSimulation, PrecisionTotals, StatsSample};
pub use dynamics::{DynamicsState, EnergyExchange};
pub use fire::{FireState, Minimization};
pub use gpu_types::{
    sw_triplet_count, sw_triplet_index, AuxParticleGpu, GpuStatsOut, PairInteractionGpu,
    ParticleGpu, ReactionRuleGpu, SimUniformsGpu, SpeciesGpu, SwTripletGpu,
};
pub use init::{draw_thermal_velocities, init_particles, try_init_particles, InitializedParticles};
pub use presets::{
    builtin_presets, find_preset, find_preset_lab_defaults, LabMetricDefault, LabProbeDefaults,
    PresetInfo,
};
pub use state::{
    pack_snapshot_particles, EngineState, ParticleF64, ParticleSnapshot, PrecisionState,
};
pub use stress::PressureTensor;
pub use yaml_compat::{
    canonicalize_param_path, cutoff_problem, ensure_features_fit, ensure_valid_config,
    parse_yaml_config, serialize_yaml_config, validate_config, OverrideUpdateError,
    ValidatedConfig, ValidationError, ValidationLevel, ValidationMessage, MAX_YAML_BYTES,
};
