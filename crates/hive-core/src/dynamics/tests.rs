use super::*;
use crate::yaml_compat::{parse_yaml_config, validate_config, ValidationLevel};

const PAIR: &str = r"
simulation:
  count: 10
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: velocityRescale
  size: { width: 9, height: 9, depth: 9 }
particles:
  A: { mass: 1.0, distribution: 1 }
  B: { mass: 5.0, distribution: 1 }
  C: { mass: 1.0, distribution: 0 }
interactions:
  wca:
    A-B: { sigma: 1.0, epsilon: 1.0 }
";

fn config(from: &str, to: &str) -> SimulationConfig {
    assert!(PAIR.contains(from));
    parse_yaml_config(&PAIR.replace(from, to)).expect("yaml")
}

#[test]
fn only_an_isolated_periodic_system_loses_the_motion_of_its_centre() {
    let dof = |from: &str, to: &str| degrees_of_freedom(&config(from, to), 10);
    assert_eq!(dof("count", "count"), 27.0);
    assert_eq!(dof("Dimensions: true", "Dimensions: false"), 18.0);
    assert_eq!(dof("velocityRescale", "none"), 27.0);
    for (from, to) in [
        ("boundary: periodic", "boundary: reflect"),
        ("boundary: periodic", "boundary: softWall"),
        ("velocityVerlet", "langevin"),
        ("velocityRescale", "langevin"),
        ("interactions:", "interactions:\n  gravity: { force: -1 }"),
        (
            "wca:\n    A-B: { sigma: 1.0, epsilon: 1.0 }",
            "tersoffSimple:\n    A-B: { A: 1, B: 1 }",
        ),
    ] {
        assert_eq!(dof(from, to), 30.0, "{to}");
    }
}

#[test]
fn a_magnetic_field_turns_the_momentum_of_equal_particles_and_creates_none() {
    let dof = |a: &str, b: &str, field: &str| {
        let yaml = PAIR
            .replace("A: { mass: 1.0,", &format!("A: {{ mass: 1.0, charge: {a},"))
            .replace("B: { mass: 5.0,", &format!("B: {{ mass: 5.0, charge: {b},"))
            .replace("interactions:", &format!("interactions:\n  {field}"));
        degrees_of_freedom(&parse_yaml_config(&yaml).expect("yaml"), 10)
    };
    let magnetic = "magneticField: { bz: 2.0 }";
    // The third species has mass one and, being neutral, the unit charge of the field's convention.
    assert_eq!(dof("1", "5", magnetic), 27.0);
    assert_eq!(dof("1", "-5", magnetic), 30.0);
    assert_eq!(dof("1", "5", "electricField: { ex: 1.0 }"), 30.0);
}

/// The warning about a start frame that drifts recommends `removeDrift` for all of these.
#[test]
fn a_drift_can_be_removed_wherever_it_would_stay() {
    let refused = |charge: &str, field: &str| {
        let yaml = PAIR
            .replace("count: 10", "count: 10\n  removeDrift: 5")
            .replace("A: { mass: 1.0,", "A: { mass: 1.0, charge: 1,")
            .replace(
                "B: { mass: 5.0,",
                &format!("B: {{ mass: 5.0, charge: {charge},"),
            )
            .replace("interactions:", &format!("interactions:\n  {field}"));
        let messages = validate_config(&parse_yaml_config(&yaml).expect("yaml"));
        messages
            .iter()
            .any(|m| m.level == ValidationLevel::Error && m.message.contains("removeDrift"))
    };
    assert!(!refused("5", "magneticField: { bz: 2.0 }"));
    assert!(refused("-5", "magneticField: { bz: 2.0 }"));
    let same = "{ bz: 2.0 }";
    assert!(!refused(
        "5",
        &format!("magneticField: {{ A: {same}, B: {same}, C: {same} }}")
    ));
    assert!(refused("5", &format!("magneticField: {{ A: {same} }}")));
    assert!(refused("5", "gravity: { force: -1 }"));
}

#[test]
fn the_drift_is_removed_in_a_magnetic_field_and_does_not_return() {
    let yaml = PAIR
        .replace("count: 10", "count: 10\n  removeDrift: 5")
        .replace("velocityRescale", "none")
        .replace("A: { mass: 1.0,", "A: { mass: 1.0, charge: 1,")
        .replace("B: { mass: 5.0,", "B: { mass: 5.0, charge: 5,")
        .replace(
            "interactions:",
            "interactions:\n  magneticField: { bz: 2.0 }",
        );
    let cfg = parse_yaml_config(&yaml).expect("yaml");
    let mut frame = crate::CpuSimulation::new(&cfg, 1).snapshot();
    for v in &mut frame.velocities {
        v[0] += 0.5;
    }
    let mut sim = crate::CpuSimulation::from_snapshot(&cfg, &frame, 1).expect("frame");
    let drift = |sim: &crate::CpuSimulation| {
        let frame = sim.snapshot();
        let mut sum = [0.0f64; 3];
        for (v, &kind) in frame.velocities.iter().zip(&frame.types) {
            let mass = f64::from(cfg.particles[kind as usize].def.mass);
            for (sum, v) in sum.iter_mut().zip(v) {
                *sum += mass * f64::from(*v) / 30.0;
            }
        }
        sum.iter().map(|x| x * x).sum::<f64>().sqrt()
    };
    sim.step(4);
    assert!(drift(&sim) > 0.4);
    // The next half kick still has the magnetic force on the drift, so the first removal leaves
    // `dT` times the drift for the second one.
    for (steps, left) in [(1, 1e-5), (4, 2e-3), (1, 1e-5), (4, 1e-5)] {
        sim.step(steps);
        assert!(drift(&sim) < left, "{}", drift(&sim));
    }
}

#[test]
fn one_particle_keeps_its_own_momentum() {
    let one = config("count: 10", "count: 1");
    assert_eq!(degrees_of_freedom(&one, 1), 3.0);
    assert_eq!(thermostatted_share(&one, 1), 1.0);
    let stopped = config("count: 10", "count: 1\n  removeDrift: 5");
    assert_eq!(degrees_of_freedom(&stopped, 1), 0.0);
}

#[test]
fn a_reaction_counts_when_it_changes_a_mass() {
    let with_reaction = |products: &str, extra: &str| {
        let rule = format!(
            "reactions:\n  - {{ reactants: [A, A], products: {products}, cutoff: 1, probability: 1 }}\n"
        );
        let yaml = PAIR.replace("count: 10", &format!("count: 10{extra}")) + &rule;
        parse_yaml_config(&yaml).expect("yaml")
    };
    let equal = with_reaction("[A, C]", "");
    assert_eq!(degrees_of_freedom(&equal, 10), 27.0);
    let heavier = with_reaction("[A, B]", "");
    assert_eq!(degrees_of_freedom(&heavier, 10), 30.0);
    let removed = with_reaction("[A, B]", "\n  removeDrift: 50");
    assert_eq!(degrees_of_freedom(&removed, 10), 27.0);
    // The energy of a reaction is not booked.
    assert!(books_energy(&config("count", "count")) && !books_energy(&equal));
}

/// Moments of the exact update (A7), and its limits for short and for long times.
#[test]
fn repeated_rescaling_draws_the_kinetic_energy_from_its_canonical_distribution() {
    let (dof, kt, dt) = (9.0, 1.7, 0.01);
    for tau in [0.002, 0.03, 0.2] {
        let mut kinetic = 1.0;
        let (mut n, mut mean, mut square, mut product, mut last) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let steps = 60_000;
        for step in 0..steps {
            let draw = RescaleDraw::new(7, step, dof, kt, dt, tau);
            kinetic *= 1.0 + draw.delta(kinetic);
            if step >= 1_000 {
                let x = kinetic - 0.5 * dof * kt;
                (n, mean, square) = (n + 1.0, mean + x, square + x * x);
                product += x * last;
                last = x;
            }
        }
        let variance: f64 = square / n;
        let expected = 0.5 * dof * kt * kt;
        // Statistical errors, with 2τ/dt + 1 steps between independent values.
        let independent = n / (2.0 * tau / dt + 1.0);
        let error = (expected / independent).sqrt();
        assert!((mean / n).abs() < 4.0 * error, "tau {tau}: {}", mean / n);
        let spread = (variance / expected - 1.0).abs();
        assert!(
            spread < 5.0 * (4.0 / independent).sqrt(),
            "tau {tau}: {spread}"
        );
        let correlation = product / square;
        assert!(
            (correlation - (-dt / tau).exp()).abs() < 0.01,
            "tau {tau}: {correlation}"
        );
    }
}

#[test]
fn draws_repeat_and_differ_between_steps_and_seeds() {
    let draw = |seed, step| RescaleDraw::new(seed, step, 300.0, 1.0, 0.004, 0.5);
    assert_eq!(draw(1, 5), draw(1, 5));
    assert_ne!(draw(1, 5), draw(1, 6));
    assert_ne!(draw(1, 5), draw(2, 5));
    // Steps beyond 32 bits do not repeat earlier ones.
    assert_ne!(draw(1, 5), draw(1, 5 + (1 << 32)));
}

#[test]
fn particles_at_rest_and_single_particles_are_left_alone() {
    let draw = RescaleDraw::new(1, 0, 3.0, 1.0, 0.01, 0.1);
    assert_eq!(draw.delta(0.0), 0.0);
    assert_eq!(draw.delta(f64::NAN), 0.0);
    assert_eq!(RescaleDraw::new(1, 0, 0.0, 1.0, 0.01, 0.1).delta(1.0), 0.0);
    // Without a target the kinetic energy decays by itself.
    let cold = RescaleDraw::new(1, 0, 3.0, 0.0, 0.01, 0.1);
    assert!((cold.delta(2.0) - ((-0.1f64).exp() - 1.0)).abs() < 1e-15);
    for delta in [-1.0, -0.5, 1e-9, 3.0] {
        let alpha = 1.0 + rescale_factor(delta);
        assert!((alpha * alpha - 1.0 - delta).abs() < 1e-14);
    }
}
