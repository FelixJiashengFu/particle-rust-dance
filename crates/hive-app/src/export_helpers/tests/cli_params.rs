use hive_analytics::AnalyticsParams;
use hive_core::{builtin_presets, parse_yaml_config, SimulationConfig};

use crate::cli::{AnalysisWindowArgs, AnalyticsCliArgs, WindowFractionArgs};
use crate::export_helpers::resolve_analytics_params;

#[test]
fn resolve_analytics_params_validates_and_applies_overrides() {
    let nacl_preset = hive_core::find_preset("07_ionic_nacl_crystal").expect("nacl preset");
    let nacl_cfg = parse_yaml_config(nacl_preset.yaml).expect("parse nacl");
    let analysis = AnalysisWindowArgs {
        order_every: Default::default(),
        thermo_every: None,
        equilibration_discard: 0.25,
        msd_fit_skip: 0.35,
    };

    let defaults = resolve_analytics_params(
        &nacl_cfg,
        &analysis,
        &AnalyticsCliArgs::default(),
        AnalyticsParams::for_config(&nacl_cfg).materials,
    )
    .expect("default analytics params");
    assert!((defaults.dbscan_radius - 3.25).abs() < 1e-6);
    assert_eq!(defaults.stats_discard, 0.25);
    assert_eq!(defaults.msd_fit_skip, 0.35);

    let custom = AnalyticsCliArgs {
        rdf_r_max: Some(11.5),
        rdf_bins: Some(48),
        sq_q_points: Some(64),
        density_axis: Some("z".to_string()),
        density_bins: Some(20),
        velocity_bins: Some(16),
        dbscan_radius: Some(4.2),
        dbscan_min_points: Some(5),
        dbscan_species: Some(vec![
            nacl_cfg.particles[0].name.to_ascii_lowercase(),
            "1".to_string(),
            "0".to_string(),
        ]),
        order_species: None,
        order_min_neighbors: None,
        max_heavy_particles: Some(1234),
    };
    let resolved =
        resolve_analytics_params(&nacl_cfg, &analysis, &custom, None).expect("custom params");
    assert_eq!(resolved.rdf_r_max, 11.5);
    assert_eq!(resolved.rdf_bins, 48);
    assert_eq!(resolved.sq_q_points, 64);
    assert_eq!(resolved.density_axis, 2);
    assert_eq!(resolved.density_bins, 20);
    assert_eq!(resolved.velocity_bins, 16);
    assert_eq!(resolved.dbscan_radius, 4.2);
    assert_eq!(resolved.dbscan_min_points, 5);
    assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));
    assert_eq!(resolved.max_heavy_particles, 1234);

    // 2D simulation rejects z / 2 axis.
    let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
    assert!(!cfg_2d.simulation.three_dimensions);
    for bad_axis in ["z", "2", "w"] {
        let cli = AnalyticsCliArgs {
            density_axis: Some(bad_axis.to_string()),
            ..Default::default()
        };
        assert!(
            resolve_analytics_params(&cfg_2d, &analysis, &cli, None).is_err(),
            "expected --density-axis {bad_axis} to fail on 2D config"
        );
    }

    // Invalid numeric ranges and unknown species.
    let bad_cases = [
        AnalyticsCliArgs {
            rdf_r_max: Some(0.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(-2.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(f32::NAN),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(f32::INFINITY),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_bins: Some(4),
            ..Default::default()
        },
        AnalyticsCliArgs {
            sq_q_points: Some(8),
            ..Default::default()
        },
        AnalyticsCliArgs {
            density_bins: Some(2),
            ..Default::default()
        },
        AnalyticsCliArgs {
            velocity_bins: Some(4),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_radius: Some(0.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_radius: Some(f32::NEG_INFINITY),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_min_points: Some(0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_species: Some(vec!["NoSuchSpecies".to_string()]),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_species: Some(vec!["99".to_string()]),
            ..Default::default()
        },
    ];
    for (i, bad) in bad_cases.iter().enumerate() {
        assert!(
            resolve_analytics_params(&nacl_cfg, &analysis, bad, None).is_err(),
            "expected invalid case {i} ({bad:?}) to be rejected"
        );
    }
}

#[test]
fn resolve_structural_options_validates_and_resolves_overrides() {
    let resolve_structural_options = |cfg: &SimulationConfig, cli: &AnalyticsCliArgs| {
        resolve_analytics_params(cfg, WindowFractionArgs::default(), cli, None)
    };

    let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
    assert!(!cfg_2d.simulation.three_dimensions);
    let cfg_3d = parse_yaml_config(
        hive_core::find_preset("19_oled_bilayer_interface")
            .expect("oled bilayer preset")
            .yaml,
    )
    .expect("parse 3d preset");
    assert!(cfg_3d.simulation.three_dimensions);

    // Valid 3D overrides with case-insensitive species name + numeric index deduplication
    let resolved = resolve_structural_options(
        &cfg_3d,
        &AnalyticsCliArgs {
            density_axis: Some("Z".to_string()),
            density_bins: Some(64),
            dbscan_radius: Some(2.75),
            dbscan_min_points: Some(5),
            dbscan_species: Some(vec!["htl".to_string(), "0".to_string(), "ETL".to_string()]),
            ..Default::default()
        },
    )
    .expect("valid structural overrides");
    assert_eq!(resolved.density_axis, 2);
    assert_eq!(resolved.density_bins, 64);
    assert_eq!(resolved.dbscan_radius, 2.75);
    assert_eq!(resolved.dbscan_min_points, 5);
    assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));

    // Reject z / 2 axis on 2D config
    for bad_axis in ["z", "2", "w"] {
        let err = resolve_structural_options(
            &cfg_2d,
            &AnalyticsCliArgs {
                density_axis: Some(bad_axis.to_string()),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --density-axis {bad_axis}");
    }

    // Reject out-of-range density_bins
    for bad_bins in [0, 3, 401] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                density_bins: Some(bad_bins),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --density-bins {bad_bins}");
    }

    // Reject non-positive or non-finite dbscan_radius
    for bad_r in [0.0, -1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                dbscan_radius: Some(bad_r),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --dbscan-radius {bad_r}");
    }

    // Reject dbscan_min_points < 1
    assert!(resolve_structural_options(
        &cfg_3d,
        &AnalyticsCliArgs {
            dbscan_min_points: Some(0),
            ..Default::default()
        },
    )
    .is_err());

    // Reject unknown species name, out-of-range index, empty entry
    for bad_species in [vec!["NoSuch"], vec!["99"], vec![""]] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                dbscan_species: Some(bad_species.into_iter().map(str::to_string).collect()),
                ..Default::default()
            },
        );
        assert!(err.is_err());
    }
}

#[test]
fn resolve_analytics_params_handles_order_species_and_min_neighbors() {
    let nacl_preset = builtin_presets()
        .iter()
        .find(|p| p.id == "07_ionic_nacl_crystal")
        .expect("07_ionic_nacl_crystal preset");
    let nacl_cfg = parse_yaml_config(nacl_preset.yaml).expect("valid nacl yaml");
    let analysis = WindowFractionArgs::default();
    let cli = AnalyticsCliArgs {
        order_species: Some(vec![
            nacl_cfg.particles[0].name.to_ascii_lowercase(),
            "1".to_string(),
            "0".to_string(),
        ]),
        order_min_neighbors: Some(4),
        ..Default::default()
    };
    let resolved =
        resolve_analytics_params(&nacl_cfg, &analysis, &cli, None).expect("valid order flags");
    assert_eq!(resolved.order_species_filter, Some(vec![0, 1]));
    assert_eq!(resolved.order_min_neighbors, Some(4));

    let bad_species = AnalyticsCliArgs {
        order_species: Some(vec!["NoSuchSpecies".to_string()]),
        ..Default::default()
    };
    assert!(resolve_analytics_params(&nacl_cfg, &analysis, &bad_species, None).is_err());

    let bad_min = AnalyticsCliArgs {
        order_min_neighbors: Some(0),
        ..Default::default()
    };
    assert!(resolve_analytics_params(&nacl_cfg, &analysis, &bad_min, None).is_err());
}
