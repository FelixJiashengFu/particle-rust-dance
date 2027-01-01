use std::collections::{BTreeMap, HashSet};

use crate::config::{normalize_ident, ForceKind, PairwiseForceRule, SimulationConfig};

use super::validation::{check_finite, ValidationLevel, ValidationMessage};

fn validate_shifted_lj_rule<'a>(
    cfg: &SimulationConfig,
    rule: &'a PairwiseForceRule,
    lj_pairs: &mut BTreeMap<(&'a String, &'a String), bool>,
    msgs: &mut Vec<ValidationMessage>,
) {
    let values = |key: &'static str| {
        rule.params
            .iter()
            .filter(move |(k, _)| normalize_ident(k) == key)
            .map(|(_, v)| *v)
    };
    let mut cutoffs = values("shiftedforcecutoff");
    let cutoff = cutoffs.next();
    let [a, b] = &rule.pair;
    let pair = (a.min(b), a.max(b));
    // A reverse pair or 'lj' alias writes the very same table slot.
    if lj_pairs
        .insert(pair, cutoff.is_some())
        .is_some_and(|prior| prior || cutoff.is_some())
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!("Duplicate Lennard-Jones definition for shifted pair {a}-{b}."),
        });
    }
    if let Some(rc) = cutoff {
        let mut sigmas = values("sigma");
        let mut epsilons = values("epsilon");
        let sigma = sigmas.next().unwrap_or(1.0);
        let epsilon = epsilons.next().unwrap_or(1.0);
        if sigmas.next().is_some()
            || epsilons.next().is_some()
            || sigma <= 0.0
            || epsilon < 0.0
            || sigma / rc >= crate::potentials::SIGMA_RATIO_MAX
        {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: format!("Shifted LJ {a}-{b} needs unambiguous sigma > 0, epsilon >= 0 and sigma/cutoff < 20."),
            });
        }
        let s = &cfg.simulation;
        let mut shortest = s.size.width.min(s.size.height);
        if s.three_dimensions {
            shortest = shortest.min(s.size.depth);
        }
        if cutoffs.next().is_some()
            || rc <= crate::potentials::R_SAFE_MIN
            || rc > s.min_grid_size
            || (s.boundary == crate::BoundaryMode::Periodic && rc >= 0.5 * shortest)
        {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: format!(
                    "Lennard-Jones {}-{} needs one shiftedForceCutoff > 0.0001, <= minGridSize and below half of each periodic length (got {rc}).",
                    rule.pair[0], rule.pair[1]
                ),
            });
        }
    }
}

pub(super) fn validate_pairwise_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    let mut lj_pairs = BTreeMap::new();
    for rule in &cfg.pairwise {
        for p in &rule.pair {
            if !names.contains(p.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Pairwise interaction `{}` references unknown species `{p}`.",
                        rule.kind.canonical_name()
                    ),
                });
            }
        }
        let [a, b] = &rule.pair;
        let name = rule.kind.canonical_name();
        for (k, &v) in &rule.params {
            check_finite(msgs, &format!("interactions.{name}.{a}-{b}.{k}"), v);
        }
        if rule.kind == ForceKind::LennardJones {
            validate_shifted_lj_rule(cfg, rule, &mut lj_pairs, msgs);
        }
        if rule.kind == ForceKind::Mie {
            let n = rule.params.get("n").copied().unwrap_or(12.0);
            let m = rule.params.get("m").copied().unwrap_or(6.0);
            if n.is_finite() && m.is_finite() && n <= m {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Warning,
                    message: format!(
                        "Mie potential requires repulsive exponent n ({n}) > m ({m})."
                    ),
                });
            }
        }
    }
}

pub(super) fn validate_three_body_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for rule in &cfg.three_body {
        if let Some(triplet) = &rule.triplet {
            for (idx, sp) in triplet.iter().enumerate() {
                if !names.contains(sp.as_str()) && !triplet[..idx].contains(sp) {
                    msgs.push(ValidationMessage {
                        level: ValidationLevel::Error,
                        message: format!(
                            "Three-body interaction `{}` references unknown species `{sp}`.",
                            rule.kind.canonical_name()
                        ),
                    });
                }
            }
        }
        let scope_label = match &rule.triplet {
            Some([a, b, c]) => format!("{a}-{b}-{c}"),
            None => "global".to_string(),
        };
        for (k, &v) in &rule.params {
            let path = format!(
                "interactions.{}.{scope_label}.{k}",
                rule.kind.canonical_name()
            );
            check_finite(msgs, &path, v);
        }
    }
    super::sw_validation::validate_stillinger_weber_rules(cfg, names, msgs);
}

pub(super) fn validate_individual_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for rule in &cfg.individual {
        if let Some(t) = &rule.target {
            if !names.contains(t.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Individual force `{}` references unknown species `{t}`.",
                        rule.kind.canonical_name()
                    ),
                });
            }
        }
        let target_label = rule.target.as_deref().unwrap_or("global");
        for (k, &v) in &rule.params {
            check_finite(
                msgs,
                &format!(
                    "interactions.{}.{target_label}.{k}",
                    rule.kind.canonical_name()
                ),
                v,
            );
        }
    }
}
