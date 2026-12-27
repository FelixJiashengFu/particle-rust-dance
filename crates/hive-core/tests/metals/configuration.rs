use hive_core::potentials::{eval_pairwise_entry, PairCutoff};
use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, validate_config, CpuSimulation,
    ForceKind, RuntimeOverrides, SimulationConfig, ValidationLevel,
};

const ALLOY: &str = "simulation:
  count: 32
  threeDimensions: true
  boundary: periodic
  size: { width: 14, height: 14, depth: 14 }
  minGridSize: 6.5
  initialCoreScale: 0.9
particles:
  Ag: { mass: 107.87, radius: 1.3 }
  Au: { mass: 196.97, radius: 1.3 }
interactions:
  suttonChen:
    Ag-Ag: { epsilon: 0.0025415, a: 4.09, n: 12, m: 6, c: 144.41, switchOn: 5.6, switchOff: 6.4 }
    Au-Au: { epsilon: 0.012793, a: 4.08, n: 10, m: 8, c: 34.408, switchOn: 5.8, switchOff: 6.4 }
    Ag-Au: {}
";

fn parse(yaml: &str) -> SimulationConfig {
    parse_yaml_config(yaml).unwrap()
}

fn problems(cfg: &SimulationConfig, level: ValidationLevel) -> Vec<String> {
    validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == level)
        .map(|m| m.message)
        .collect()
}

#[test]
fn all_spellings_name_the_same_potential_and_survive_a_round_trip() {
    let cfg = parse(ALLOY);
    ensure_valid_config(&cfg).unwrap();
    for name in [
        "sutton_chen",
        "SuttonChen",
        "finnis_sinclair",
        "Finnis-Sinclair",
    ] {
        assert_eq!(
            parse(&ALLOY.replace("suttonChen", name)).pairwise,
            cfg.pairwise
        );
    }
    let yaml = serialize_yaml_config(&cfg).unwrap();
    assert!(yaml.contains("suttonChen"));
    let copy = parse(&yaml);
    assert_eq!(copy.pairwise, cfg.pairwise);
    assert!(copy.has_sutton_chen() && !copy.requires_local_count());
    assert_eq!(copy.pairwise[2].kind, ForceKind::SuttonChen);
    assert!(copy.pairwise[2].params.is_empty());
}

#[test]
fn unlike_pairs_take_the_published_means_unless_a_value_is_given() {
    let table = parse(ALLOY).to_gpu_pair_table();
    let [epsilon, a, n, m] = table[1].tersoff_a;
    assert!((epsilon - (0.0025415f32 * 0.012793).sqrt()).abs() < 1e-9);
    assert!((a - (4.09f32 * 4.08).sqrt()).abs() < 1e-6);
    assert_eq!([n, m], [11.0, 7.0]);
    assert!((table[1].sw_angle[2] - 5.7).abs() < 1e-6 && table[1].sw_angle[3] == 6.4);
    // The embedding energy belongs to the metal at the center, never to a pair.
    assert_eq!(table[1].tersoff_b[0], 0.0);
    assert!((table[0].tersoff_b[0] - 144.41 * 0.0025415).abs() < 1e-7);
    assert_eq!(table[1].tersoff_a, table[2].tersoff_a);
    assert_eq!(table[1].sw_angle, table[2].sw_angle);

    let given = ALLOY.replace("Ag-Au: {}", "Au-Ag: { epsilon: 0.006, n: 10.4 }");
    let table = parse(&given).to_gpu_pair_table();
    assert_eq!(table[1].tersoff_a, [0.006, a, 10.4, 7.0]);
}

#[test]
fn the_range_of_a_metal_is_its_window() {
    for entry in parse(ALLOY).to_gpu_pair_table() {
        assert_eq!(PairCutoff::from_entry(&entry), PairCutoff::Finite(6.4));
        assert_eq!(eval_pairwise_entry(&entry, 6.4, -0.1, 1e5), (0.0, 0.0));
        let (energy, force) = eval_pairwise_entry(&entry, 2.9, 0.0, 1e5);
        assert!(energy > 0.0 && force > 0.0);
        // Both densities pull. The energy of the pair is that of the repulsion alone.
        let (same, less) = eval_pairwise_entry(&entry, 2.9, -0.1, 1e5);
        assert!(same == energy && less < force);
        // The cap applies to the sum of both parts.
        assert_eq!(eval_pairwise_entry(&entry, 2.9, 0.0, 1e-3).1, 1e-3);
    }
}

#[test]
fn incomplete_and_unphysical_rules_are_refused() {
    let silver = "epsilon: 0.0025415, a: 4.09, n: 12, m: 6, c: 144.41, switchOn: 5.6";
    for (from, to, reason) in [
        ("epsilon: 0.0025415, ", "", "needs epsilon"),
        ("a: 4.09, ", "", "needs a"),
        (", c: 144.41", "", "needs c"),
        (
            ", switchOff: 6.4 }\n    Au",
            " }\n    Au",
            "needs switchOff",
        ),
        ("n: 12", "n: 6", "m < n"),
        ("n: 12", "n: 21", "m < n"),
        ("c: 144.41", "c: -1", "positive"),
        ("a: 4.09", "a: 0", "positive"),
        ("a: 4.09", "a: large", "positive"),
        ("c: 144.41", "c: 144.41, sigma: 1", "unrecognized"),
        ("c: 144.41", "c: 144.41, C: 2", "duplicate"),
        ("Ag-Au: {}", "Ag-Au: { c: 40 }", "cannot have c"),
        ("Ag-Au: {}", "Ag-Au: { switchOff: 6 }", "both switchOn"),
        ("Ag-Au: {}", "Ag-Au: {}\n    Au-Ag: {}", "duplicate"),
        ("minGridSize: 6.5", "minGridSize: 6.3", "minGridSize"),
        ("width: 14", "width: 12.7", "half the shortest"),
        ("switchOn: 5.8", "switchOn: 6.5", "switchOn < switchOff"),
        (
            "  suttonChen:",
            "  tersoff_simple:\n    Ag-Ag: { beta: 0.2 }\n  suttonChen:",
            "cannot be combined",
        ),
    ] {
        assert!(ALLOY.contains(from), "{from}");
        let bad = parse(&ALLOY.replacen(from, to, 1));
        let errors = problems(&bad, ValidationLevel::Error).join("; ");
        assert!(errors.contains(reason), "{to}: {errors}");
        assert!(bad.try_to_gpu_pair_table().is_err(), "{to}");
    }
    assert!(ALLOY.contains(silver));
    let alone = ALLOY.replace(&format!("    Ag-Ag: {{ {silver}, switchOff: 6.4 }}\n"), "");
    let errors = problems(&parse(&alone), ValidationLevel::Error).join("; ");
    assert!(
        errors.contains("needs rules for Ag-Ag and Au-Au"),
        "{errors}"
    );
}

#[test]
fn a_missing_alloy_rule_and_a_low_force_cap_give_advice() {
    assert!(problems(&parse(ALLOY), ValidationLevel::Warning).is_empty());
    let apart = parse(&ALLOY.replace("    Ag-Au: {}\n", ""));
    let warnings = problems(&apart, ValidationLevel::Warning).join("; ");
    assert!(warnings.contains("no rule for Ag-Au"), "{warnings}");
    let capped = parse(&ALLOY.replace("minGridSize: 6.5", "minGridSize: 6.5\n  maxForce: 5"));
    let warnings = problems(&capped, ValidationLevel::Warning).join("; ");
    assert!(warnings.contains("maxForce"), "{warnings}");
}

#[test]
fn live_parameters_reach_the_pairs_and_the_mixed_values() {
    let cfg = parse(ALLOY);
    let mut sim = CpuSimulation::new(&cfg, 3);
    // Random starts keep 0.9 of the distance between neighbors in the crystal.
    let x = sim.snapshot().positions;
    for (i, a) in x.iter().enumerate() {
        for b in &x[..i] {
            let d = cfg.min_image_delta(*a, *b).map(|d| d * d);
            assert!(d.iter().sum::<f32>().sqrt() > 0.9 * 4.08 * 0.5f32.sqrt());
        }
    }
    let start = sim.stats().sum_pe;
    let mut overrides = RuntimeOverrides::default();
    overrides.set_param("interactions.suttonChen.Ag-Ag.c", 150.0);
    overrides.set_param("interactions.finnis_sinclair.Au-Au.epsilon", 0.0135);
    sim.update_overrides(&overrides).unwrap();
    let table = sim.config().to_gpu_pair_table();
    assert!((table[0].tersoff_b[0] - 150.0 * 0.0025415).abs() < 1e-6);
    assert!((table[1].tersoff_a[0] - (0.0025415f32 * 0.0135).sqrt()).abs() < 1e-9);
    assert!(sim.stats().sum_pe < start);
    // A value that breaks the model leaves the run as it was.
    let kept = sim.stats().sum_pe;
    overrides.set_param("interactions.suttonChen.Ag-Ag.m", 13.0);
    assert!(sim.update_overrides(&overrides).is_err());
    assert_eq!(sim.stats().sum_pe, kept);
}
