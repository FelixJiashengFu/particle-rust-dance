use hive_core::config::normalize_ident;
use hive_core::{ForceKind, PairwiseForceRule, SimulationConfig};

#[derive(Debug, Clone, PartialEq)]
pub struct EditableForceParam {
    pub path: String,
    pub group: String,
    pub label: String,
    pub value: f32,
    pub min: f32,
    pub max: f32,
}

pub fn list_editable_force_params(config: &SimulationConfig) -> Vec<EditableForceParam> {
    let mut out = Vec::new();
    for rule in &config.pairwise {
        let group = format!(
            "{} ({}-{})",
            rule.kind.canonical_name(),
            rule.pair[0],
            rule.pair[1]
        );
        for (k, &v) in &rule.params {
            let (min, max) =
                suggest_metal_bounds(rule, k, v).unwrap_or_else(|| suggest_param_bounds(k, v));
            out.push(EditableForceParam {
                path: SimulationConfig::canonical_pair_param_path(&rule.pair, rule.kind, k),
                group: group.clone(),
                label: k.clone(),
                value: v,
                min,
                max,
            });
        }
    }
    for rule in &config.three_body {
        let scope = match &rule.triplet {
            Some([a, b, c]) => format!("{a}-{b}-{c}"),
            None => "global".to_string(),
        };
        let group = format!("{} ({})", rule.kind.canonical_name(), scope);
        for (k, &v) in &rule.params {
            let (min, max) = suggest_param_bounds(k, v);
            out.push(EditableForceParam {
                path: SimulationConfig::canonical_sw_param_path(rule.triplet.as_ref(), k),
                group: group.clone(),
                label: k.clone(),
                value: v,
                min,
                max,
            });
        }
    }
    for rule in &config.individual {
        let tgt = rule.target.as_deref().unwrap_or("global");
        let group = format!("{} ({})", rule.kind.canonical_name(), tgt);
        for (k, &v) in &rule.params {
            let (min, max) = suggest_param_bounds(k, v);
            out.push(EditableForceParam {
                path: SimulationConfig::canonical_indiv_param_path(
                    rule.target.as_deref(),
                    rule.kind,
                    k,
                ),
                group: group.clone(),
                label: k.clone(),
                value: v,
                min,
                max,
            });
        }
    }
    push_electrostatics(config, &mut out);
    out
}

/// Parameters of metals are often given in eV and Angstrom, where `epsilon` is near 0.01. The
/// ranges below keep the exponents in the order that the model needs.
fn suggest_metal_bounds(rule: &PairwiseForceRule, param: &str, value: f32) -> Option<(f32, f32)> {
    if rule.kind != ForceKind::SuttonChen || value <= 0.0 {
        return None;
    }
    let other = |name: &str| {
        let mut params = rule.params.iter();
        params.find_map(|(key, &v)| (normalize_ident(key) == name).then_some(v))
    };
    match normalize_ident(param).as_str() {
        "epsilon" | "c" => Some((0.1 * value, 4.0 * value)),
        "a" => Some((0.5 * value, 2.0 * value)),
        "n" => Some((other("m").unwrap_or(0.5) + 0.5, 20.0)),
        "m" => Some((0.5, (other("n").unwrap_or(20.0) - 0.5).max(value))),
        _ => None,
    }
}

/// Scalars of the `electrostatics` block, within the limits that its checks accept.
fn push_electrostatics(config: &SimulationConfig, out: &mut Vec<EditableForceParam>) {
    let Some(e) = &config.electrostatics else {
        return;
    };
    let s = &config.simulation;
    let mut longest = s.min_grid_size;
    if s.boundary == hive_core::BoundaryMode::Periodic {
        longest = longest.min(0.499 * s.size.shortest_edge(s.three_dimensions));
    }
    let ewald = e.method == hive_core::ElectrostaticsMethod::Ewald;
    let scalars = [
        ("constant", Some(e.constant), 1e-3, 4.0 * e.constant),
        ("cutoff", Some(e.cutoff), 0.5 * e.cutoff, longest),
        ("tolerance", ewald.then_some(e.tolerance), 1e-6, 0.01),
        ("alpha", e.alpha, 0.01, 8.0 / e.cutoff),
        ("dielectric", e.dielectric, 1.0, 100.0),
    ];
    for (label, value, min, max) in scalars {
        let Some(value) = value.filter(|v| v.is_finite()) else {
            continue;
        };
        out.push(EditableForceParam {
            path: format!("electrostatics.{label}"),
            group: format!("electrostatics ({})", e.method.name()),
            label: label.to_string(),
            value,
            min: min.min(value),
            max: max.max(value),
        });
    }
}

pub fn suggest_param_bounds(param: &str, value: f32) -> (f32, f32) {
    let norm = normalize_ident(param);
    match norm.as_str() {
        "de" | "epsilon" => (0.0, (value.abs() * 4.0).max(20.0)),
        "sigma" | "re" | "r0" | "cutoff" => (0.05, (value.abs() * 3.0).max(15.0)),
        "a" | "alpha" | "kappa" | "gamma" => (0.0, (value.abs() * 4.0).max(12.0)),
        "strength" | "force" | "fx" | "fy" | "fz" | "ex" | "ey" | "ez" | "bx" | "by" | "bz" => {
            let span = (value.abs() * 4.0).max(10.0);
            (-span, span)
        }
        "costheta0" => (-1.0, 1.0),
        _ => {
            if value < 0.0 {
                let span = (value.abs() * 3.0).max(5.0);
                (-span, span)
            } else {
                (0.0, (value * 3.0).max(10.0))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metals_list_every_parameter_with_a_range_the_model_accepts() {
        let yaml = include_str!("../../../../tools/examples/metals/copper-nickel.yml");
        let config = hive_core::parse_yaml_config(yaml).unwrap();
        let params = list_editable_force_params(&config);
        // Seven for each pure metal. The mixed pair has none of its own.
        assert_eq!(params.len(), 14);
        for p in &params {
            assert!(p.group.starts_with("suttonChen ("), "{}", p.group);
            assert!(p.min < p.value && p.value < p.max, "{p:?}");
            assert!(p.path.contains(".suttonChen."), "{}", p.path);
            if !p.label.starts_with("switch") {
                for value in [p.min, p.max] {
                    let mut edited = config.clone();
                    assert!(edited.set_param_by_path(&p.path, value), "{}", p.path);
                    hive_core::ensure_valid_config(&edited).unwrap();
                }
            }
        }
    }

    #[test]
    fn electrostatic_scalars_can_be_edited_and_survive_saving() {
        let yaml = include_str!("../../../../tools/examples/molten-salt.yml");
        let config = hive_core::parse_yaml_config(yaml).expect("example");
        let params = list_editable_force_params(&config);
        let mut labels = Vec::new();
        for param in params
            .iter()
            .filter(|p| p.group == "electrostatics (ewald)")
        {
            assert_eq!(config.get_param_by_path(&param.path), Some(param.value));
            assert!(param.min < param.value && param.value <= param.max);
            for value in [param.min, param.max] {
                let mut edited = config.clone();
                assert!(edited.set_param_by_path(&param.path, value));
                hive_core::ensure_valid_config(&edited).expect(&param.path);
            }
            labels.push(param.label.as_str());
        }
        assert_eq!(labels, ["constant", "cutoff", "tolerance"]);

        let state = crate::app_state::StudioState::from_yaml(
            yaml,
            None,
            None,
            1,
            crate::ui::i18n::UiLang::En,
        )
        .expect("state");
        assert!(!state.sim.is_force_free_config());
        let saved = hive_core::serialize_yaml_config(state.sim.effective_config()).expect("yaml");
        let reopened = hive_core::parse_yaml_config(&saved).expect("saved file");
        assert_eq!(reopened.electrostatics, config.electrostatics);
    }
}
