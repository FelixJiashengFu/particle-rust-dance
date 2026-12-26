use hive_core::barostat::interaction_range;
use hive_core::potentials::{eval_pairwise_entry, PairCutoff};
use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, AuxParticleGpu, CpuSimulation,
    ParticleGpu, SimulationConfig,
};

const EXAMPLE: &str = include_str!("../../../tools/examples/switched-morse.yml");
const WINDOW: &str = ", switchOn: 1.5, switchOff: 2.5";

fn config(terms: &str) -> SimulationConfig {
    let base = EXAMPLE.split_once("interactions:").unwrap().0;
    parse_yaml_config(&format!("{base}interactions:\n{terms}")).unwrap()
}

fn rule(name: &str, params: &str, suffix: &str) -> String {
    format!("  {name}:\n    A-A: {{ {params}{suffix} }}\n")
}

/// Independent untruncated energy functions in double precision.
fn potential(name: &str, r: f64) -> f64 {
    match name {
        "morse" => (1.0 - (-2.0 * (r - 1.0)).exp()).powi(2) - 1.0,
        "lennardJones" => 4.0 * (r.powi(-12) - r.powi(-6)),
        "yukawa" => 1.5 * (-0.5 * r).exp() / r,
        "gaussian" => (-2.0 * (r - 1.0).powi(2)).exp(),
        "harmonic" => (r - 1.0).powi(2),
        "mie" => 4.0 * (r.powi(-8) - r.powi(-4)),
        "buckingham" => 160.0 * (-4.0 * r).exp() - 0.25 / r.powi(6),
        _ => unreachable!(),
    }
}

#[test]
fn all_radial_switches_include_the_derivative_and_vanish_at_the_edge() {
    let h = 1e-5;
    for (kind, params) in [
        ("morse", "De: 1, a: 2, re: 1"),
        ("lennardJones", "sigma: 1, epsilon: 1"),
        ("yukawa", "strength: 1.5, kappa: 0.5"),
        ("gaussian", "A: 1, sigma: 0.5, r0: 1"),
        ("harmonic", "k: 2, r0: 1"),
        ("mie", "sigma: 1, epsilon: 1, n: 8, m: 4"),
        ("buckingham", "A: 160, B: 4, C: 0.25, r_min: 0.5"),
    ] {
        let cfg = config(&rule(kind, params, WINDOW));
        ensure_valid_config(&cfg).unwrap();
        let copy = parse_yaml_config(&serialize_yaml_config(&cfg).unwrap()).unwrap();
        let entry = copy.to_gpu_pair_table()[0];
        assert_eq!(PairCutoff::from_entry(&entry), PairCutoff::Finite(2.5));
        assert_eq!(entry.morse[3], 6.25f32.next_up());
        let reference = |r: f64| {
            let x = (r - 1.5).clamp(0.0, 1.0);
            potential(kind, r) * (1.0 - 10.0 * x.powi(3) + 15.0 * x.powi(4) - 6.0 * x.powi(5))
        };
        for r in [
            1.2, 1.5, 1.51, 1.75, 1.999, 2.0, 2.001, 2.4, 2.499, 2.5, 2.7,
        ] {
            let (u, f) = eval_pairwise_entry(&entry, r, 0.0, 1e5);
            let r = f64::from(r);
            let negative_gradient = (reference(r - h) - reference(r + h)) / (2.0 * h);
            assert!(
                (reference(r) - f64::from(u)).abs() < 2e-6,
                "{kind} U({r})={u}"
            );
            assert!(
                (negative_gradient - f64::from(f)).abs() < 4e-6,
                "{kind} F({r})={f}, expected {negative_gradient}"
            );
            if r >= 2.5 {
                assert_eq!((u, f), (0.0, 0.0));
            }
        }
    }
}

#[test]
fn the_switch_mask_does_not_shorten_other_terms() {
    let short = rule("morse", "De: 1, a: 2, re: 1", WINDOW);
    let long = rule("harmonic", "k: 2, r0: 1, cutoff: 3", "");
    let mut cfg = config(&(short.clone() + &long));
    cfg.simulation.min_grid_size = 3.0;
    ensure_valid_config(&cfg).unwrap();
    let entry = cfg.to_gpu_pair_table()[0];
    assert_eq!(PairCutoff::from_entry(&entry), PairCutoff::Finite(3.0));
    assert_eq!(
        eval_pairwise_entry(&entry, 2.75, 0.0, 1e5),
        (1.75 * 1.75, -3.5)
    );
    let mixed = config(&(short.clone() + &rule("gaussian", "A: 1", "")));
    let m = mixed.to_gpu_pair_table()[0];
    assert_eq!(PairCutoff::from_entry(&m), PairCutoff::Unbounded);
    assert_eq!(PairCutoff::longest_finite(&m), Some(2.5));
    let both = config(&(short + &rule("gaussian", "A: 1", WINDOW)));
    assert_eq!(
        interaction_range(&both.to_gpu_pair_table()),
        PairCutoff::Finite(2.5)
    );
}

#[test]
fn a_smooth_boundary_admits_pressure_control_and_an_invalid_range_is_rejected() {
    let smooth=EXAMPLE.replace("integrator: velocityVerlet",
        "integrator: langevin\n  targetVelocity: 1.8\n  langevinGamma: 1\n  barostat: cellRescale\n  targetPressure: 1");
    ensure_valid_config(&parse_yaml_config(&smooth).unwrap()).unwrap();
    assert!(ensure_valid_config(
        &parse_yaml_config(&smooth.replace(", switchOn: 1.9, switchOff: 2.5", "")).unwrap()
    )
    .is_err());
    for text in [
        rule("morse", "a: 1", ", switchOn: 1"),
        rule("morse", "a: 1", ", switchOff: 1"),
        rule("morse", "a: 1", ", switchOn: 1, switchOff: 1"),
        rule("morse", "a: 1", ", switchOn: -1, switchOff: 2"),
        rule("morse", "a: 1", ", switchOn: 1, switchOff: 3"),
        rule("morse", "a: 1", ", switchStart: 1, switchOff: 2"),
        rule("morse", "switch_on: 1", WINDOW),
        rule("wca", "sigma: 1", WINDOW),
        rule("yukawa", "strength: 1, cutoff: 2", WINDOW),
        rule("lennardJones", "sigma: 1, shiftedForceCutoff: 2", WINDOW),
        rule("morse", "a: 1", WINDOW) + &rule("mie", "n: 12", ", switchOn: 1, switchOff: 2.5"),
    ] {
        let cfg = config(&text);
        assert!(ensure_valid_config(&cfg).is_err(), "{text}");
        assert!(cfg.try_to_gpu_pair_table().is_err(), "{text}");
    }
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.size.depth = 5.0;
    assert!(ensure_valid_config(&cfg).is_err());
}

#[test]
fn two_particles_leave_the_range_without_a_jump_in_energy() {
    let mut cfg = config(&rule("harmonic", "k: 2, r0: 1", WINDOW));
    cfg.simulation.count = 2;
    cfg.simulation.initial_lattice = false;
    let pair = (0..2)
        .map(|i| ParticleGpu {
            pos_radius: [3.0 + 1.6 * i as f32, 3.0, 3.0, 0.25],
            vel_inv_mass: [2.0 * i as f32 - 1.0, 0.0, 0.0, 1.0],
            meta: [0, i, u32::MAX, 0],
            ..Default::default()
        })
        .collect();
    let mut sim = CpuSimulation::from_particles(&cfg, pair, vec![AuxParticleGpu::default(); 2], 42);
    let energy = |sim: &CpuSimulation| sim.stats().sum_pe + sim.stats().sum_ke;
    let initial = energy(&sim);
    for _ in 0..320 {
        sim.step(1);
        assert!((energy(&sim) - initial).abs() < 6e-5);
    }
    assert_eq!(sim.stats().sum_pe, 0.0);
    assert_eq!(sim.stats().sum_virial, 0.0);
    assert!(sim.snapshot().forces.iter().all(|f| *f == [0.0; 3]));
}
