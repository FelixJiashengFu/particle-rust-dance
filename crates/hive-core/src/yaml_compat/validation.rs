use std::collections::HashSet;

use anyhow::Result;

use crate::config::{
    split_pair_name, FiniteCheck, ParticleField, SimField, SimulationConfig, MAX_GRID_CELLS,
    MAX_PARTICLE_COUNT, MAX_PASSES_PER_FRAME, MAX_SPECIES_COUNT,
};

use super::interaction_validation::{
    validate_individual_rules, validate_pairwise_rules, validate_three_body_rules,
};
pub use super::validation_types::{
    OverrideUpdateError, ValidatedConfig, ValidationError, ValidationLevel, ValidationMessage,
};

#[derive(Clone, Copy)]
struct GridFiniteness {
    min_grid: bool,
    width: bool,
    height: bool,
    depth: bool,
}

/// Pushes a `ValidationLevel::Error` if `value` is NaN or infinite.
pub(super) fn check_finite(msgs: &mut Vec<ValidationMessage>, field: &str, value: f32) -> bool {
    if !value.is_finite() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!("`{field}` must be a finite number (got {value})."),
        });
        false
    } else {
        true
    }
}

fn validate_simulation_limits_and_dt(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    if cfg.particles.is_empty() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "No particle species defined under `particles`.".into(),
        });
    } else if cfg.simulation.count > 0
        && cfg
            .particles
            .iter()
            .all(|s| s.def.distribution.is_finite() && s.def.distribution <= 0.0)
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "All species have `distribution <= 0`; cannot spawn particles.".into(),
        });
    }

    if cfg.simulation.count > MAX_PARTICLE_COUNT {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`{}` ({}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT}).",
                SimField::Count.canonical_path(),
                cfg.simulation.count
            ),
        });
    }

    if cfg.particles.len() > MAX_SPECIES_COUNT {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`particles` defines {} species, exceeding the maximum allowed species count ({MAX_SPECIES_COUNT}).",
                cfg.particles.len()
            ),
        });
    }

    let dt_path = SimField::Dt.canonical_path();
    if check_finite(msgs, dt_path, cfg.simulation.dt) {
        if cfg.simulation.dt <= 0.0 {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: format!("`{dt_path}` must be > 0."),
            });
        } else if cfg.simulation.dt > 0.02 {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Warning,
                message: format!(
                    "`{dt_path} = {}` is large; steep potentials may become unstable.",
                    cfg.simulation.dt
                ),
            });
        }
    }

    if cfg.simulation.passes_per_frame == 0
        || cfg.simulation.passes_per_frame > MAX_PASSES_PER_FRAME
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`{}` must be in 1..={MAX_PASSES_PER_FRAME}, got {}.",
                SimField::PassesPerFrame.canonical_path(),
                cfg.simulation.passes_per_frame
            ),
        });
    }
}

fn validate_simulation_scalars(
    cfg: &SimulationConfig,
    msgs: &mut Vec<ValidationMessage>,
) -> GridFiniteness {
    let min_grid_path = SimField::MinGridSize.canonical_path();
    let min_grid = check_finite(msgs, min_grid_path, cfg.simulation.min_grid_size);
    if min_grid && cfg.simulation.min_grid_size <= 0.0 {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!("`{min_grid_path}` must be > 0."),
        });
    }

    let width = check_finite(
        msgs,
        SimField::SizeX.canonical_path(),
        cfg.simulation.size.width,
    );
    let height = check_finite(
        msgs,
        SimField::SizeY.canonical_path(),
        cfg.simulation.size.height,
    );
    let depth = check_finite(
        msgs,
        SimField::SizeZ.canonical_path(),
        cfg.simulation.size.depth,
    );

    if (width && cfg.simulation.size.width <= 0.0)
        || (height && cfg.simulation.size.height <= 0.0)
        || (cfg.simulation.three_dimensions && depth && cfg.simulation.size.depth <= 0.0)
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "Active `simulation.size` dimensions must be > 0.".into(),
        });
    }

    for &field in SimField::ALL
        .iter()
        .filter(|field| field.finite_check() == FiniteCheck::Scalar)
    {
        if let Some(value) = cfg.simulation.field(field) {
            check_finite(msgs, field.canonical_path(), value);
        }
    }
    if let Err(e) = cfg
        .simulation
        .lattice_side()
        .and_then(|_| cfg.cell_species())
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: e.to_string(),
        });
    }

    GridFiniteness {
        min_grid,
        width,
        height,
        depth,
    }
}

fn validate_particles(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for sp in &cfg.particles {
        for &field in ParticleField::ALL {
            let value = sp.def.field(field);
            let is_finite = check_finite(
                msgs,
                &format!("particles.{}.{}", sp.name, field.canonical_name()),
                value,
            );
            if field == ParticleField::Mass && is_finite && value <= 0.0 {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Species `{}` has non-positive mass {}.",
                        sp.name, sp.def.mass
                    ),
                });
            }
        }
        if let Some(conv) = &sp.def.convert_to {
            check_finite(
                msgs,
                &format!("particles.{}.convertTo.chance", sp.name),
                conv.chance,
            );
            if !names.contains(conv.target_type.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Species `{}` convertTo references unknown species `{}`.",
                        sp.name, conv.target_type
                    ),
                });
            }
        }
    }
}

fn validate_annealing_and_reactions(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for (idx, stage) in cfg.annealing.iter().enumerate() {
        check_finite(
            msgs,
            &format!("annealing[{idx}].start_target_v2"),
            stage.start_target_v2,
        );
        check_finite(
            msgs,
            &format!("annealing[{idx}].end_target_v2"),
            stage.end_target_v2,
        );
        check_finite(msgs, &format!("annealing[{idx}].strength"), stage.strength);
    }

    for (idx, rxn) in cfg.reactions.iter().enumerate() {
        for r in rxn.reactants.iter().chain(rxn.products.iter()) {
            if !names.contains(r.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!("Reaction references unknown species `{r}`."),
                });
            }
        }
        check_finite(msgs, &format!("reactions[{idx}].cutoff"), rxn.cutoff);
        check_finite(
            msgs,
            &format!("reactions[{idx}].probability"),
            rxn.probability,
        );
        check_finite(
            msgs,
            &format!("reactions[{idx}].energy_barrier"),
            rxn.energy_barrier,
        );
    }
}

fn validate_bonds_and_live_params(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let species_list = cfg.species_names();
    for (idx, br) in cfg.bond_rules.iter().enumerate() {
        if split_pair_name(&br.pair, &species_list).is_none() {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Warning,
                message: format!("Bond rule `{}` does not match two known species.", br.pair),
            });
        }
        check_finite(msgs, &format!("bond_rules[{idx}].cutoff"), br.cutoff);
        if let Some(radius) = br.radius {
            check_finite(msgs, &format!("bond_rules[{idx}].radius"), radius);
        }
        if let Some(color) = br.color {
            for (c_idx, c) in color.iter().copied().enumerate() {
                check_finite(msgs, &format!("bond_rules[{idx}].color[{c_idx}]"), c);
            }
        }
    }

    for lp in &cfg.live_params {
        check_finite(msgs, &format!("live_params.{}.min", lp.path), lp.min);
        check_finite(msgs, &format!("live_params.{}.max", lp.path), lp.max);
        check_finite(
            msgs,
            &format!("live_params.{}.default", lp.path),
            lp.default,
        );
    }
}

fn validate_grid_capacity(
    cfg: &SimulationConfig,
    fin: GridFiniteness,
    msgs: &mut Vec<ValidationMessage>,
) {
    let is_3d = cfg.simulation.three_dimensions;
    let grid_inputs_valid = fin.min_grid
        && cfg.simulation.min_grid_size > 0.0
        && fin.width
        && cfg.simulation.size.width > 0.0
        && fin.height
        && cfg.simulation.size.height > 0.0
        && (!is_3d || (fin.depth && cfg.simulation.size.depth > 0.0));

    if !grid_inputs_valid {
        return;
    }

    let bx = cfg.simulation.size.width.max(1e-3);
    let by = cfg.simulation.size.height.max(1e-3);
    let bz = if is_3d {
        cfg.simulation.size.depth.max(1e-3)
    } else {
        1.0
    };
    // Same `floor()` cell counts as `SimulationConfig::effective_grid`.
    let min_grid = cfg.simulation.min_grid_size.max(1e-3) + cfg.simulation.neighbor_skin.max(0.0);
    let raw_nx = (bx / min_grid).floor().max(1.0) as u64;
    let raw_ny = (by / min_grid).floor().max(1.0) as u64;
    let raw_nz = if is_3d {
        (bz / min_grid).floor().max(1.0) as u64
    } else {
        1
    };
    if raw_nx.saturating_mul(raw_ny).saturating_mul(raw_nz) > MAX_GRID_CELLS as u64 {
        let eff = cfg.effective_grid_size();
        msgs.push(ValidationMessage {
            level: ValidationLevel::Info,
            message: format!(
                "Spatial grid auto-scaled from minGridSize={} to {:.2} to fit within {MAX_GRID_CELLS} cells.",
                cfg.simulation.min_grid_size, eff
            ),
        });
    }
}

/// Validates a `SimulationConfig` for structural errors and physics/numerical stability warnings.
pub fn validate_config(cfg: &SimulationConfig) -> Vec<ValidationMessage> {
    let mut msgs = Vec::new();
    let names: HashSet<&str> = cfg.particles.iter().map(|s| s.name.as_str()).collect();
    validate_simulation_limits_and_dt(cfg, &mut msgs);
    let fin = validate_simulation_scalars(cfg, &mut msgs);
    validate_particles(cfg, &names, &mut msgs);
    validate_pairwise_rules(cfg, &names, &mut msgs);
    if let Err(error) = cfg.pair_ranges() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: error.to_string(),
        });
    }
    validate_three_body_rules(cfg, &names, &mut msgs);
    validate_individual_rules(cfg, &names, &mut msgs);
    super::magnetic::validate(cfg, &mut msgs);
    validate_annealing_and_reactions(cfg, &names, &mut msgs);
    validate_bonds_and_live_params(cfg, &mut msgs);
    validate_grid_capacity(cfg, fin, &mut msgs);
    super::barostat_validation::validate_barostat(cfg, &mut msgs);
    super::validate_features(cfg, &mut msgs);
    msgs
}

/// Returns `Ok(())` if `validate_config(cfg)` emits no `ValidationLevel::Error` diagnostics,
/// or an error listing all blocking validation errors.
pub fn ensure_valid_config(cfg: &SimulationConfig) -> Result<()> {
    let errors: Vec<String> = validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message)
        .collect();
    if !errors.is_empty() {
        anyhow::bail!(
            "Configuration validation failed:\n  - {}",
            errors.join("\n  - ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::config::{ForceKind, ParticleDef, SpeciesSpec, ThreeBodyForceRule};
    use crate::yaml_compat::parse_yaml_config;

    fn minimal_valid_config() -> SimulationConfig {
        let yaml = r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size:
    width: 30
    height: 30
    depth: 30
particles:
  Si:
    mass: 1.0
    radius: 1.0
    distribution: 1.0
"#;
        parse_yaml_config(yaml).expect("parse minimal config")
    }

    #[test]
    fn validates_three_body_unknown_species_in_triplet() {
        let mut cfg = minimal_valid_config();
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "Ghost".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 21.0)]),
        });

        let err = ValidatedConfig::try_new(cfg).expect_err("unknown three-body species must fail");
        let msgs: Vec<&str> = err.errors().map(|m| m.message.as_str()).collect();
        assert!(
            msgs.iter()
                .any(|m| m.contains("Three-body interaction `stillinger_weber`")
                    && m.contains("Ghost")),
            "unexpected validation errors: {msgs:?}"
        );
    }

    #[test]
    fn validates_three_body_known_species_and_global_rule() {
        let mut cfg = minimal_valid_config();
        cfg.particles.push(SpeciesSpec {
            name: "O".into(),
            def: ParticleDef::default(),
        });
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "O".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 21.0)]),
        });
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: None,
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 5.0)]),
        });

        ValidatedConfig::try_new(cfg).expect("known triplet and global rule should pass");
    }

    #[test]
    fn reports_non_finite_three_body_params_and_grid_autoscaling() {
        let mut cfg = minimal_valid_config();
        cfg.simulation.min_grid_size = 0.01;
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "Si".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), f32::NAN)]),
        });

        let diagnostics = validate_config(&cfg);
        assert!(diagnostics.iter().any(|m| m.level == ValidationLevel::Error
            && m.message
                .contains("interactions.stillinger_weber.Si-Si-Si.lambda")));
        assert!(diagnostics
            .iter()
            .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")));
    }
}
