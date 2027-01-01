use hive_core::{
    parse_yaml_config, CpuSimulation, OverrideUpdateError, RuntimeOverrides, ValidatedConfig,
};

const LJ: &str = include_str!("../../../tools/examples/lj-fluid.yml");

#[test]
fn last_alias_wins_and_removal_does_not_revive_a_previous_value() {
    let cfg = parse_yaml_config(LJ).unwrap();
    let mut edits = RuntimeOverrides::default();
    for (older, newer) in [
        ("simulation.dt", "simulation.dT"),
        ("simulation.size.x", "simulation.size.width"),
        ("simulation.target_velocity", "simulation.targetVelocity"),
    ] {
        edits.set_param(older, 0.003);
        edits.set_param(newer, 0.005);
        let live = cfg.apply_overrides(&edits);
        assert_eq!(live.get_param_by_path(older), Some(0.005), "{older}");
        assert_eq!(edits.params.remove(newer), Some(0.005));
        assert!(
            edits.is_empty(),
            "shadowed override survived reset: {older}"
        );
    }
}

#[test]
fn non_finite_overrides_are_rejected_before_integer_conversion_or_clamping() {
    let cfg = ValidatedConfig::try_new(parse_yaml_config(LJ).unwrap()).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 43);
    let mut accepted = RuntimeOverrides::default();
    accepted.sim.dt = Some(0.003);
    sim.update_overrides(&accepted).unwrap();
    sim.step(2);
    let before = sim.engine_state().to_bytes();
    let settings = sim.config().clone();
    for path in [
        "simulation.passesPerFrame",
        "simulation.removeDrift",
        "simulation.conversionRate",
        "simulation.initTemperature",
        "particles.Ar.mass",
        "particles.Ar.distribution",
    ] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut edits = accepted.clone();
            edits.sim.dt = Some(0.008);
            edits.set_param(path, bad);
            let err = cfg.apply_overrides(&edits).unwrap_err();
            assert!(err.to_string().contains(path), "{err}");
            assert!(matches!(
                sim.update_overrides(&edits),
                Err(OverrideUpdateError::InvalidConfig(_))
            ));
            assert_eq!(sim.config(), &settings);
            assert!(sim.engine_state().to_bytes() == before);
        }
    }
}

#[test]
fn a_finite_alias_cannot_conceal_an_invalid_typed_override() {
    let cfg = ValidatedConfig::try_new(parse_yaml_config(LJ).unwrap()).unwrap();
    let mut edits = RuntimeOverrides::default();
    edits.sim.target_velocity = Some(f32::NAN);
    edits
        .params
        .insert("simulation.targetVelocity".into(), 0.25);
    let err = cfg.apply_overrides(&edits).unwrap_err();
    assert!(err.to_string().contains("simulation.targetVelocity"));
}

#[test]
fn adjacent_integer_edits_above_float_precision_drop_the_shadowing_path() {
    let mut edits = RuntimeOverrides::default();
    edits.sim.barostat_every = Some(1 << 24);
    edits.params.insert("simulation.barostatEvery".into(), 8.);
    edits.edit_sim(|s| s.barostat_every = Some((1 << 24) + 1));
    assert!(edits.params.is_empty());
    assert_eq!(edits.sim.barostat_every, Some((1 << 24) + 1));
}
