//! Unified parameter path parser shared by reflection, YAML canonicalization, and serialization.

use super::bonds::split_pair_name;
use super::electrostatics::ElectrostaticsField;
use super::particle_field::{parse_particle_field, ParticleField};
use super::reflection::normalize_ident;
use super::schema::{ForceKind, SimulationConfig};
use super::sim_field::{parse_sim_field, parse_size_axis, SimField};

/// Unified parsed parameter path shared by reflection, YAML canonicalization, and serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CanonicalParamPath<'a> {
    Simulation(SimField),
    Particle {
        species: &'a str,
        field: ParticleField,
    },
    Pairwise {
        kind: ForceKind,
        pair: [String; 2],
        param: &'a str,
    },
    ThreeBody {
        kind: ForceKind,
        scope: ThreeBodyScopeMatch,
        param: &'a str,
    },
    Individual {
        kind: ForceKind,
        target: Option<&'a str>,
        param: &'a str,
    },
    Electrostatics(ElectrostaticsField),
}

impl<'a> CanonicalParamPath<'a> {
    pub(crate) fn parse(path: &'a str, species_names: &[String]) -> Option<Self> {
        let parts: Vec<&str> = path.split('.').collect();
        match parts.as_slice() {
            ["simulation", field] => parse_sim_field(field).map(Self::Simulation),
            ["simulation", size, axis] if normalize_ident(size) == "size" => {
                parse_size_axis(axis).map(Self::Simulation)
            }
            ["electrostatics", field] => {
                ElectrostaticsField::parse(field).map(Self::Electrostatics)
            }
            ["particles", species, field] => {
                if !species_names.iter().any(|s| s == species) {
                    return None;
                }
                parse_particle_field(field).map(|field| Self::Particle { species, field })
            }
            ["interactions", force, param] => {
                let kind = ForceKind::from_yaml_name(force)?;
                kind.is_individual().then_some(Self::Individual {
                    kind,
                    target: None,
                    param,
                })
            }
            ["interactions", first, second, param] => {
                let (kind, scope_str) = if let Some(k) = ForceKind::from_yaml_name(first) {
                    (k, *second)
                } else {
                    (ForceKind::from_yaml_name(second)?, *first)
                };
                if kind.is_pairwise() {
                    let (a, b) = split_pair_name(scope_str, species_names)?;
                    Some(Self::Pairwise {
                        kind,
                        pair: [a, b],
                        param,
                    })
                } else if kind.is_three_body() {
                    let scope = parse_three_body_scope(scope_str, species_names)?;
                    Some(Self::ThreeBody { kind, scope, param })
                } else if kind.is_individual() {
                    let target = if matches!(scope_str, "global" | "all" | "*") {
                        None
                    } else {
                        Some(scope_str)
                    };
                    Some(Self::Individual {
                        kind,
                        target,
                        param,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(crate) fn to_canonical_string(&self) -> String {
        match self {
            Self::Simulation(field) => field.canonical_path().to_string(),
            Self::Particle { species, field } => {
                format!("particles.{species}.{}", field.canonical_name())
            }
            Self::Pairwise { kind, pair, param } => {
                SimulationConfig::canonical_pair_param_path(pair, *kind, param)
            }
            Self::ThreeBody { kind, scope, param } => {
                let scope_str = match scope {
                    ThreeBodyScopeMatch::Global => "global".to_string(),
                    ThreeBodyScopeMatch::Triplet([a, b, c]) => format!("{a}-{b}-{c}"),
                };
                format!("interactions.{}.{scope_str}.{param}", kind.canonical_name())
            }
            Self::Individual {
                kind,
                target,
                param,
            } => SimulationConfig::canonical_indiv_param_path(*target, *kind, param),
            Self::Electrostatics(field) => format!("electrostatics.{}", field.key()),
        }
    }
}

/// Parsed three-body scope matching `parse_interactions` semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ThreeBodyScopeMatch {
    Global,
    Triplet([String; 3]),
}

/// Parses a three-body scope string (`"global"`, `"all"`, `"*"`, `"A-B-C"`, `"A-B"`, or `"A"`).
pub(crate) fn parse_three_body_scope(
    scope: &str,
    species_names: &[String],
) -> Option<ThreeBodyScopeMatch> {
    let scope = scope.trim();
    if matches!(scope, "global" | "all" | "*") {
        return Some(ThreeBodyScopeMatch::Global);
    }
    // Exact species names may contain dashes, so match them before splitting.
    if species_names.iter().any(|s| s == scope) {
        return Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(|_| {
            scope.to_string()
        })));
    }
    // Serialization expands a one-species shorthand to name-name-name.
    if let Some(name) = species_names.iter().find(|name| {
        name.contains('-')
            && scope
                .strip_prefix(name.as_str())
                .and_then(|rest| rest.strip_prefix('-'))
                .and_then(|rest| rest.strip_prefix(name.as_str()))
                .and_then(|rest| rest.strip_prefix('-'))
                == Some(name.as_str())
    }) {
        return Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(|_| {
            name.clone()
        })));
    }
    let parts: Vec<&str> = scope.split('-').map(str::trim).collect();
    if parts.len() == 3 && parts.iter().all(|p| !p.is_empty()) {
        Some(ThreeBodyScopeMatch::Triplet([
            parts[0].to_string(),
            parts[1].to_string(),
            parts[2].to_string(),
        ]))
    } else if parts.len() == 2 && parts.iter().all(|p| !p.is_empty()) {
        Some(ThreeBodyScopeMatch::Triplet([
            parts[0].to_string(),
            parts[1].to_string(),
            parts[1].to_string(),
        ]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hyphenated_species_takes_precedence_over_three_body_shorthand() {
        let names = vec!["A-B".to_string()];
        for scope in [" A-B ", "A-B-A-B-A-B"] {
            assert_eq!(
                parse_three_body_scope(scope, &names),
                Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(
                    |_| "A-B".to_string()
                )))
            );
        }
    }

    #[test]
    fn canonical_param_path_normalizes_sim_size_particle_and_interactions() {
        let species = vec!["Si".to_string(), "O".to_string()];

        assert_eq!(
            CanonicalParamPath::parse("simulation.dt", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.dT")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.dT", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.dT")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.size.x", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.size.width")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.size.width", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.size.width")
        );
        assert_eq!(
            CanonicalParamPath::parse("particles.Si.Mass", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("particles.Si.mass")
        );
        assert_eq!(
            CanonicalParamPath::parse("particles.Unknown.mass", &species),
            None
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.stillinger_weber.Si.lambda", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("interactions.stillinger_weber.Si-Si-Si.lambda")
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.stillinger_weber.Typo.lambda", &species),
            None
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.gravity.force", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("interactions.gravity.global.force")
        );
    }
}
