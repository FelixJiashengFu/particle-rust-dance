mod anchor_guard;
mod barostat_validation;
mod electrostatics_validation;
mod ensemble_validation;
mod force_suggestions;
mod magnetic;
mod metal_validation;
mod neighbor_validation;
mod param_tags;
mod parser;
mod serializer;
mod sw_validation;
mod validation;

/// Maximum allowed YAML input size (1 MiB) to prevent memory exhaustion on untrusted configs.
pub const MAX_YAML_BYTES: usize = 1024 * 1024;

pub use barostat_validation::cutoff_problem;
pub use parser::parse_yaml_config;
pub use serializer::{canonicalize_param_path, serialize_yaml_config};
pub use validation::{
    ensure_valid_config, validate_config, OverrideUpdateError, ValidatedConfig, ValidationError,
    ValidationLevel, ValidationMessage,
};

/// Checks of single features that need no other result of the validation.
fn validate_features(cfg: &crate::SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    neighbor_validation::validate(cfg, msgs);
    metal_validation::validate(cfg, msgs);
    ensemble_validation::validate(cfg, msgs);
    electrostatics_validation::validate(cfg, msgs);
}

/// Refuses combinations in which a neighbor list, electrostatics, a metal, velocity rescaling, drift
/// removal or a FIRE search would give wrong results. The engines call this when they are built, also
/// from a configuration that no file check has seen. All of these settings are newer than v0.19.0,
/// so that a configuration without them is never refused here.
pub fn ensure_features_fit(cfg: &crate::SimulationConfig) -> anyhow::Result<()> {
    let mut msgs = Vec::new();
    validate_features(cfg, &mut msgs);
    let errors: Vec<String> = msgs
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message)
        .collect();
    anyhow::ensure!(errors.is_empty(), "{}", errors.join(" "));
    Ok(())
}
