use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, try_init_particles,
    BoundaryMode, CpuSimulation, SimulationConfig,
};

fn input() -> SimulationConfig {
    parse_yaml_config(
        r"
simulation:
  count: 48
  size: {width: 16, height: 12, depth: 9}
  initialCoreScale: 0.95
  threeDimensions: false
  boundary: periodic
  minGridSize: 3
particles:
  A: {mass: 1, radius: 0.4, distribution: 1}
  B: {mass: 1, radius: 0.6, distribution: 1}
interactions:
  wca:
    A-A: {sigma: 1.1, epsilon: 1}
    A-B: {sigma: 1.15, epsilon: 1}
  mie:
    A-B: {sigma: 1.25, epsilon: 1, n: 12, m: 6}
",
    )
    .unwrap()
}

#[test]
fn every_pair_respects_the_requested_core_size_including_across_the_seam() {
    let mut cfg = input();
    ensure_valid_config(&cfg).unwrap();
    cfg = parse_yaml_config(&serialize_yaml_config(&cfg).unwrap()).unwrap();
    assert_eq!(cfg.simulation.initial_core_scale, Some(0.95));
    for (three, width, n) in [
        (false, 16.0, 64),
        (true, 2.0, 40),
        (true, 1.1, 25),
        (false, 3., 10),
    ] {
        cfg.simulation.three_dimensions = three;
        cfg.simulation.count = n;
        cfg.simulation.size.width = width;
        for boundary in [BoundaryMode::Periodic, BoundaryMode::Reflect] {
            cfg.simulation.boundary = boundary;
            for seed in [1, 42, 999] {
                let init = try_init_particles(&cfg, seed).unwrap();
                let again = try_init_particles(&cfg, seed).unwrap();
                let edges = cfg.simulation.size.as_array(three);
                for (i, p) in init.particles.iter().enumerate() {
                    assert_eq!(p.pos_radius, again.particles[i].pos_radius);
                    for q in &init.particles[..i] {
                        let min = match (p.type_id(), q.type_id()) {
                            (0, 0) => 1.1,
                            (1, 1) => 1.2,
                            _ => 1.25,
                        } * 0.95;
                        let mut r2 = 0.0;
                        for (k, &edge) in edges.iter().enumerate().take(if three { 3 } else { 2 }) {
                            let mut dx = (p.pos_radius[k] - q.pos_radius[k]).abs();
                            if boundary == BoundaryMode::Periodic {
                                dx = dx.min(edge - dx);
                            }
                            r2 += dx * dx;
                        }
                        assert!(r2.sqrt() + 1e-6 >= min);
                    }
                }
            }
        }
    }
}

#[test]
fn a_failed_placement_never_replaces_the_live_run_or_falls_back_to_overlap() {
    let mut cfg = input();
    let mut live = CpuSimulation::try_new(&cfg, 42).unwrap();
    live.step(4);
    let saved = live.engine_state().to_bytes();
    cfg.simulation.initial_core_scale = Some(100.);
    assert!(try_init_particles(&cfg, 12)
        .err()
        .unwrap()
        .to_string()
        .contains("could not place particle"));
    assert!(live.try_reload_config(&cfg, 12).is_err());
    assert_eq!(live.engine_state().to_bytes(), saved);
    assert_eq!(live.config().simulation.initial_core_scale, Some(0.95));
    for bad in [0., -1., f32::INFINITY, f32::NAN] {
        cfg.simulation.initial_core_scale = Some(bad);
        assert!(ensure_valid_config(&cfg).is_err());
        assert!(try_init_particles(&cfg, 12).is_err());
    }
    cfg.simulation.initial_core_scale = Some(1.);
    cfg.simulation.initial_lattice = true;
    cfg.simulation.count = 100;
    assert!(ensure_valid_config(&cfg).is_err());
}

#[test]
fn finite_range_variants_keep_counts_and_explicitly_bound_each_pair_law() {
    use hive_core::potentials::PairCutoff;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut checked = 0;
    for file in std::fs::read_dir(root.join("tools/examples/finite-range")).unwrap() {
        let file = file.unwrap();
        if file.path().extension().is_none_or(|ext| ext != "yml") {
            continue;
        }
        let source = root.join("presets").join(file.file_name());
        let baseline = parse_yaml_config(&std::fs::read_to_string(source).unwrap()).unwrap();
        let cfg = parse_yaml_config(&std::fs::read_to_string(file.path()).unwrap()).unwrap();
        ensure_valid_config(&cfg).unwrap();
        assert_eq!(cfg.simulation.count, baseline.simulation.count);
        assert_eq!(cfg.simulation.dt, baseline.simulation.dt);
        assert_eq!(cfg.simulation.max_force, baseline.simulation.max_force);
        assert_eq!(cfg.particles, baseline.particles);
        assert!(cfg
            .to_gpu_pair_table()
            .iter()
            .all(|p| !matches!(PairCutoff::from_entry(p), PairCutoff::Unbounded)));
        assert!(cfg.has_conservative_tersoff() || cfg.simulation.initial_core_scale.is_some());
        checked += 1;
    }
    assert_eq!(checked, 7);
}
