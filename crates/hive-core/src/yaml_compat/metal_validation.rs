use super::{ValidationLevel, ValidationMessage};
use crate::SimulationConfig;

/// Advice for metals. Wrong parameters are errors of the pair table.
pub(super) fn validate(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let Ok(pairs) = cfg.metal_pairs() else {
        return;
    };
    let mut warn = |message| {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Warning,
            message,
        });
    };
    let name = |i: usize| cfg.particles[i].name.as_str();
    let metals: Vec<usize> = pairs.keys().filter(|(i, j)| i == j).map(|p| p.0).collect();
    for (k, &i) in metals.iter().enumerate() {
        for &j in &metals[k + 1..] {
            let (a, b) = (name(i), name(j));
            // Another potential can bind two metals on purpose.
            let bare = !cfg.pairwise.iter().any(|rule| {
                let [x, y] = &rule.pair;
                (*x == *a && *y == *b) || (*x == *b && *y == *a)
            });
            if bare && !pairs.contains_key(&(i, j)) {
                warn(format!(
                    "`suttonChen` has no rule for {a}-{b}, so that these metals do not attract each other. Add `{a}-{b}: {{}}` to use the mean parameters of both."
                ));
            }
        }
    }
    // Repulsion of nearest neighbors in the fcc crystal, `a / sqrt(2)` apart. Thermal motion and
    // melting bring atoms close enough for a multiple of it.
    let strongest = pairs
        .values()
        .map(|p| p.n * p.epsilon * std::f32::consts::SQRT_2.powf(p.n + 1.0) / p.a)
        .fold(0.0, f32::max);
    if cfg.simulation.max_force < 10.0 * strongest {
        warn(format!(
            "`simulation.maxForce` ({}) can cut off collisions between metal atoms. Neighbors in the crystal already repel each other with {strongest:.3}. Use at least ten times this value.",
            cfg.simulation.max_force
        ));
    }
}
