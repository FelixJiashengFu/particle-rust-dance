use super::{ValidationLevel, ValidationMessage};
use crate::electrostatics::{initial_charge, EwaldPlan};
use crate::{Electrostatics, ElectrostaticsMethod, ForceKind, SimulationConfig};

/// Particles times wave vectors from which a step takes more than about 20 ms on a laptop GPU and
/// 200 ms on its processor (Apple M2).
const SLOW_SUM: f64 = 2e8;

/// Checks the `electrostatics` block and what it needs from the rest of the file.
pub(super) fn validate(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let Some(e) = &cfg.electrostatics else {
        return;
    };
    let mut warnings = Vec::new();
    if let Err(error) = cfg.check_electrostatics() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!("{error:#}."),
        });
        return;
    }
    check_unused_settings(e, &mut warnings);
    check_charges(cfg, e, &mut warnings);
    check_pairs(cfg, &mut warnings);
    if e.method != ElectrostaticsMethod::Ewald && !cfg.simulation.barostat.is_none() {
        warnings.push(format!(
            "The pressure of `{}` leaves out the ions beyond the cutoff and can be wrong in an ionic system. Compare the density with `method: ewald`.",
            e.method.name()
        ));
    }
    msgs.extend(warnings.into_iter().map(|message| ValidationMessage {
        level: ValidationLevel::Warning,
        message,
    }));
    describe_ewald(cfg, e, msgs);
}

fn check_unused_settings(e: &Electrostatics, warnings: &mut Vec<String>) {
    use ElectrostaticsMethod::{DampedShiftedForce, Ewald, ReactionField};
    for (key, set, used) in [
        ("alpha", e.alpha.is_some(), e.method != ReactionField),
        ("kmax", e.kmax.is_some(), e.method == Ewald),
        (
            "dielectric",
            e.dielectric.is_some(),
            e.method == ReactionField,
        ),
    ] {
        if set && !used {
            warnings.push(format!(
                "`electrostatics.{key}` has no effect with `method: {}`.",
                e.method.name()
            ));
        }
    }
    if e.method == ReactionField && e.dielectric.is_some_and(f32::is_finite) {
        warnings.push(
            "With a finite `electrostatics.dielectric` the force jumps at the cutoff, so that the energy of a constant-energy run drifts. Leave it out for a conductor.".into(),
        );
    }
    if e.method == DampedShiftedForce && e.alpha.is_some_and(|a| a * e.cutoff > 4.0) {
        warnings.push(
            "`electrostatics.alpha` times `cutoff` is above 4. The damped shifted force then drops a part of the interaction that no other term replaces.".into(),
        );
    }
}

fn check_charges(cfg: &SimulationConfig, e: &Electrostatics, warnings: &mut Vec<String>) {
    if cfg.particles.iter().all(|s| s.def.charge == 0.0) {
        warnings.push(
            "`electrostatics` has no effect, because no species has a `charge`. Set `particles.<name>.charge`.".into(),
        );
        return;
    }
    let Some((net, ions)) = initial_charge(cfg) else {
        return;
    };
    let largest = cfg
        .particles
        .iter()
        .fold(0.0f32, |q, s| q.max(s.def.charge.abs()));
    if net.abs() > 1e-6 * f64::from(largest) * ions as f64 {
        let consequence = if e.method == ElectrostaticsMethod::Ewald {
            "The Ewald sum adds a uniform background of the opposite charge"
        } else {
            "This method assumes that every ion is screened by its neighbors, and the result will depend on the cutoff"
        };
        warnings.push(format!(
            "The particles have the net charge {net:.6}. {consequence}. Check `charge`, `distribution` and `count`."
        ));
    }
}

fn check_pairs(cfg: &SimulationConfig, warnings: &mut Vec<String>) {
    let charge = |name: &str| {
        let species = cfg.particles.iter().find(|s| s.name == name);
        species.map_or(0.0, |s| s.def.charge)
    };
    for rule in &cfg.pairwise {
        let [a, b] = &rule.pair;
        if rule.kind == ForceKind::Yukawa && charge(a) * charge(b) != 0.0 {
            warnings.push(format!(
                "The pair {a}-{b} has a `yukawa` or `coulomb` rule and also interacts through `electrostatics`. Its charges may count twice. Remove one of them."
            ));
        }
    }
    for (i, a) in cfg.particles.iter().enumerate() {
        for b in &cfg.particles[i..] {
            let bare = !cfg.pairwise.iter().any(|rule| {
                let [x, y] = &rule.pair;
                (*x == a.name && *y == b.name) || (*x == b.name && *y == a.name)
            });
            if bare && a.def.charge * b.def.charge < 0.0 {
                warnings.push(format!(
                    "{} and {} attract each other and have no other pair rule. Without a repulsive core they collapse. Add one, such as `wca`.",
                    a.name, b.name
                ));
            }
        }
    }
}

fn describe_ewald(cfg: &SimulationConfig, e: &Electrostatics, msgs: &mut Vec<ValidationMessage>) {
    let Ok(Some(plan)) = EwaldPlan::for_config(cfg) else {
        return;
    };
    let s = &cfg.simulation;
    let error = plan.error_in(s.size.as_array(s.three_dimensions));
    let waves = plan.vectors().len();
    let summary = format!(
        "Ewald sum with alpha {:.4} and {waves} wave vectors, estimated relative force error {:.1e}.",
        plan.alpha(),
        error.total()
    );
    let work = f64::from(s.count) * waves as f64;
    let (level, message) = if error.total() > 3.0 * f64::from(e.tolerance) {
        let hint = if error.real > error.reciprocal {
            "Increase `alpha` or `cutoff`"
        } else {
            "Increase `kmax` or decrease `alpha`"
        };
        (
            ValidationLevel::Warning,
            format!("{summary} The tolerance is {}. {hint}.", e.tolerance),
        )
    } else if work > SLOW_SUM {
        (
            ValidationLevel::Warning,
            format!("{summary} The direct sum will be slow for {} particles. A longer `cutoff` with a matching `minGridSize` needs fewer wave vectors.", s.count),
        )
    } else {
        (ValidationLevel::Info, summary)
    };
    msgs.push(ValidationMessage { level, message });
}
