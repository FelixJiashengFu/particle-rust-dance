//! Parameter checks for the conservative coordination model. They also apply
//! when an engine is constructed directly without the YAML validation pass.
use std::collections::BTreeSet;

use anyhow::{ensure, Result};

use crate::config::{normalize_ident, BoundaryMode, ForceKind, SimulationConfig};

impl SimulationConfig {
    pub(crate) fn validate_conservative_tersoff(&self) -> Result<()> {
        if !self.has_conservative_tersoff() {
            return Ok(());
        }
        let s = &self.simulation;
        let cutoff = |r: f32, d: f32, name: &str| {
            let end = r + d;
            ensure!(
                r.is_finite() && d.is_finite() && r >= d && d >= 1e-5 && end.is_finite(),
                "tersoff_conservative {name} requires cutoffR >= cutoffD >= 0.00001"
            );
            ensure!(
                end <= s.min_grid_size,
                "tersoff_conservative {name} range {end} exceeds minGridSize"
            );
            ensure!(
                s.boundary != BoundaryMode::Periodic || end < 0.5 * s.size.shortest_edge(s.three_dimensions),
                "tersoff_conservative {name} range {end} must be below half of every periodic box edge"
            );
            Ok::<_, anyhow::Error>(())
        };
        cutoff(s.cutoff_r, s.cutoff_d, "coordination")?;
        let mut pairs = BTreeSet::new();
        for rule in &self.pairwise {
            ensure!(
                rule.kind != ForceKind::TersoffSimple,
                "choose either tersoff_conservative or tersoff_simple for all bond-order rules"
            );
            if rule.kind != ForceKind::TersoffConservative {
                continue;
            }
            let [a, b] = &rule.pair;
            ensure!(
                pairs.insert((a.min(b), a.max(b))),
                "duplicate tersoff_conservative rule for {a}-{b}"
            );
            let (mut r, mut d) = (s.cutoff_r, s.cutoff_d);
            let mut keys = BTreeSet::new();
            for (key, &value) in &rule.params {
                ensure!(
                    value.is_finite() && value >= 0.0,
                    "tersoff_conservative {a}-{b} needs finite, nonnegative {key}"
                );
                let normalized = normalize_ident(key);
                let field = match normalized.as_str() {
                    "a" | "b" | "beta" | "lambda1" | "lambda2" => normalized.as_str(),
                    "n" => {
                        ensure!(value >= 1.0, "tersoff_conservative {a}-{b} requires n >= 1");
                        "n"
                    }
                    "cutoffr" | "cutoffstart" => {
                        r = value;
                        "cutoffr"
                    }
                    "cutoffd" | "cutoffend" => {
                        d = value;
                        "cutoffd"
                    }
                    _ => anyhow::bail!(
                        "unrecognized tersoff_conservative parameter {key} for {a}-{b}"
                    ),
                };
                ensure!(
                    keys.insert(field.to_owned()),
                    "duplicate tersoff_conservative parameter {key} for {a}-{b}"
                );
            }
            cutoff(r, d, &format!("pair {a}-{b}"))?;
        }
        Ok(())
    }
}
