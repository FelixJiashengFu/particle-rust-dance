use std::fs;
use std::path::PathBuf;

use super::super::{cmd_analyze, cmd_run, hydrate_analysis_trajectory};
use super::{cpu_run_args, SMALL_TEST_CONFIG_YAML};
use crate::cli::{AnalyzeArgs, FrameSelector};

fn base_analyze_args(trajectory: PathBuf) -> AnalyzeArgs {
    AnalyzeArgs {
        trajectory,
        config: None,
        preset: None,
        frame: FrameSelector::Last,
        start_step: None,
        stop_step: None,
        out_csv: None,
        out_json: None,
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        include_curves: false,
        seed: None,
        set: Vec::new(),
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    }
}

#[test]
fn hydrate_analysis_trajectory_gates_order_history_on_bundle_targets() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    // Generate a trajectory WITHOUT embedded order metrics.
    let xyz_no_order = dir.path().join("no_order.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_no_order.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = false;
    cmd_run(run_args).expect("generate trajectory without embedded order");

    // Standalone CSV-only run (--out-rdf, no --out-json/--out-dir) skips order_history.
    let mut rdf_only_args = base_analyze_args(xyz_no_order.clone());
    rdf_only_args.out_rdf = Some(dir.path().join("rdf_only.csv"));
    let hydrated_rdf_only =
        hydrate_analysis_trajectory(&rdf_only_args).expect("hydrate rdf-only analysis");
    assert!(
        hydrated_rdf_only.hydrated.order_history.is_empty(),
        "order_history must be skipped when neither --out-json nor --out-dir is set"
    );

    // Bundle run (--out-json alongside --out-rdf) computes full order_history.
    let mut json_and_rdf_args = base_analyze_args(xyz_no_order.clone());
    json_and_rdf_args.out_rdf = Some(dir.path().join("rdf_with_json.csv"));
    json_and_rdf_args.out_json = Some(dir.path().join("summary.json"));
    let hydrated_json =
        hydrate_analysis_trajectory(&json_and_rdf_args).expect("hydrate json+rdf analysis");
    assert_eq!(
        hydrated_json.hydrated.order_history.len(),
        5,
        "order_history must be computed for all 5 frames when --out-json is set"
    );

    // Bundle directory run (--out-dir) also computes full order_history.
    let mut dir_args = base_analyze_args(xyz_no_order.clone());
    dir_args.out_dir = Some(dir.path().join("bundle_dir"));
    let hydrated_dir = hydrate_analysis_trajectory(&dir_args).expect("hydrate out-dir analysis");
    assert_eq!(
        hydrated_dir.hydrated.order_history.len(),
        5,
        "order_history must be computed for all 5 frames when --out-dir is set"
    );

    // Bundle run with --max-heavy-particles below snapshot size still skips order recomputation.
    let mut heavy_guarded_args = base_analyze_args(xyz_no_order);
    heavy_guarded_args.out_json = Some(dir.path().join("summary_guarded.json"));
    heavy_guarded_args.analytics.max_heavy_particles = Some(8);
    let hydrated_guarded =
        hydrate_analysis_trajectory(&heavy_guarded_args).expect("hydrate heavy-guarded analysis");
    assert!(
        hydrated_guarded.hydrated.order_history.is_empty(),
        "max_heavy_particles guard must still skip order recomputation for oversized snapshots"
    );
}

#[test]
fn cmd_analyze_out_rdf_matches_with_and_without_bundle_output() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path, 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = false;
    cmd_run(run_args).expect("generate trajectory");

    let rdf_standalone = dir.path().join("rdf_standalone.csv");
    let mut standalone_args = base_analyze_args(xyz_path.clone());
    standalone_args.out_rdf = Some(rdf_standalone.clone());
    cmd_analyze(standalone_args).expect("cmd_analyze --out-rdf standalone");

    let rdf_with_json = dir.path().join("rdf_with_json.csv");
    let summary_json = dir.path().join("summary.json");
    let mut bundle_args = base_analyze_args(xyz_path);
    bundle_args.out_rdf = Some(rdf_with_json.clone());
    bundle_args.out_json = Some(summary_json.clone());
    cmd_analyze(bundle_args).expect("cmd_analyze --out-rdf --out-json");

    let standalone_csv = fs::read_to_string(&rdf_standalone).expect("read standalone rdf");
    let bundle_csv = fs::read_to_string(&rdf_with_json).expect("read bundle rdf");
    assert!(!standalone_csv.is_empty());
    assert_eq!(
        standalone_csv, bundle_csv,
        "--out-rdf output must be identical whether or not --out-json is requested"
    );

    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&summary_json).expect("read summary json"))
            .expect("parse summary json");
    assert_eq!(
        summary["order_history"]["samples_recorded"], 5,
        "summary.json must still contain full order_history when --out-json is set"
    );
}

#[test]
fn cli_analyze_and_studio_replay_surface_non_orthogonal_and_degenerate_lattice_errors() {
    use hive_analytics::ConfigMismatchPolicy;

    let dir = tempfile::tempdir().expect("create temp test dir");
    let cases = [
        (
            "hexagonal.xyz",
            "1\nLattice=\"10 0 0 5 8.660254 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=0 Time=0.0\nA 1.0 2.0 3.0\n",
            "non-orthogonal",
        ),
        (
            "zero_length.xyz",
            "1\nLattice=\"10 0 0 0 0 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=0 Time=0.0\nA 1.0 2.0 3.0\n",
            "degenerate zero-length",
        ),
    ];

    for (filename, content, expected_reason) in cases {
        let path = dir.path().join(filename);
        fs::write(&path, content).expect("write test xyz");

        let analyze_err = cmd_analyze(base_analyze_args(path.clone()))
            .expect_err(&format!("CLI analyze must reject {filename}"));
        let analyze_msg = format!("{analyze_err:#}");
        assert!(
            analyze_msg.contains("frame 1") && analyze_msg.contains("line 2"),
            "CLI analyze missing frame/line context for {filename}: {analyze_msg}"
        );
        assert!(
            analyze_msg.contains(expected_reason),
            "CLI analyze missing `{expected_reason}` for {filename}: {analyze_msg}"
        );
        assert!(
            analyze_msg.contains("axis-aligned orthorhombic cell"),
            "CLI analyze missing orthorhombic hint for {filename}: {analyze_msg}"
        );

        let replay_err = crate::studio::replay::prepare_trajectory_from_path(
            &path,
            1 << 20,
            64,
            None,
            ConfigMismatchPolicy::FallbackToSynthesized,
        )
        .err()
        .unwrap_or_else(|| panic!("Studio replay must reject {filename}"));
        assert!(
            replay_err.contains("frame 1") && replay_err.contains("line 2"),
            "Studio replay missing frame/line context for {filename}: {replay_err}"
        );
        assert!(
            replay_err.contains(expected_reason),
            "Studio replay missing `{expected_reason}` for {filename}: {replay_err}"
        );
        assert!(
            replay_err.contains("axis-aligned orthorhombic cell"),
            "Studio replay missing orthorhombic hint for {filename}: {replay_err}"
        );
    }
}

fn assert_no_qualified_neighbors(path: &std::path::Path) {
    let report: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let rows = report["curves"]["order_history"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    assert!(rows.iter().all(|row| row[1] == 0.0), "{rows:?}");
    assert_eq!(report["order_parameters"]["qualified_fraction"], 0.0);
}

#[test]
fn order_filters_apply_to_each_xyz_frame_and_history_sample() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut args = cpu_run_args(path("small.yml"), 4, path("run.json"));
    args.out_xyz = Some(path("run.xyz"));
    args.xyz_every = Some(1);
    args.xyz_include_analytics = true;
    args.include_curves = true;
    // There are only 64 particles, so none can have 64 neighbors.
    args.analytics.order_min_neighbors = Some(64);
    args.analytics.rdf_bins = Some(12);
    args.analytics.rdf_r_max = Some(8.0);
    cmd_run(args).unwrap();
    assert_no_qualified_neighbors(&path("run.json"));
    let frames = hive_analytics::read_extended_xyz_frames(&path("run.xyz")).unwrap();
    assert_eq!(frames.len(), 5);
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(path("run.json")).unwrap()).unwrap();
    let cutoff = report["order_parameters"]["cutoff_used"].as_f64().unwrap();
    let last = frames.last().unwrap().order.as_ref().unwrap();
    assert!((f64::from(last.cutoff_used) - cutoff).abs() < 1e-6);
    for frame in frames {
        let order = frame.order.unwrap();
        assert_eq!(order.qualified_fraction, 0.0);
        assert!(order.per_particle_psi6.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn analyze_recomputes_embedded_order_when_filters_are_requested() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut args = cpu_run_args(path("small.yml"), 4, path("run.json"));
    args.out_xyz = Some(path("run.xyz"));
    args.xyz_every = Some(1);
    args.xyz_include_analytics = true;
    args.analytics.order_min_neighbors = Some(1);
    cmd_run(args).unwrap();
    let frames = hive_analytics::read_extended_xyz_frames(&path("run.xyz")).unwrap();
    assert!(frames
        .iter()
        .any(|frame| frame.order.as_ref().unwrap().qualified_fraction > 0.0));
    let mut analysis = base_analyze_args(path("run.xyz"));
    analysis.include_curves = true;
    analysis.out_json = Some(path("analyzed.json"));
    analysis.analytics.order_min_neighbors = Some(64);
    cmd_analyze(analysis).unwrap();
    assert_no_qualified_neighbors(&path("analyzed.json"));
}

#[test]
fn resume_rejects_changes_to_the_sampled_order_species() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut args = cpu_run_args(path("small.yml"), 4, path("run.json"));
    args.analytics.order_species = Some(vec!["ligand".into()]);
    args.restart.checkpoint = Some(path("run.ckpt"));
    cmd_run(args.clone()).unwrap();
    args.restart.resume = true;
    args.steps = 6;
    args.analytics.order_species = Some(vec!["monomer".into()]);
    let err = cmd_run(args).unwrap_err();
    assert!(format!("{err:#}").contains("species_filter"), "{err:#}");
}

#[test]
fn run_and_sweep_apply_species_filter_to_periodic_and_final_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut args = cpu_run_args(path("small.yml"), 4, path("run.json"));
    args.out_xyz = Some(path("run.xyz"));
    args.xyz_every = Some(3);
    args.xyz_include_analytics = true;
    args.include_curves = true;
    args.analytics.order_species = Some(vec!["monomer".into()]);
    args.analytics.order_min_neighbors = Some(1);
    cmd_run(args.clone()).unwrap();
    crate::experiment::cmd_sweep(crate::cli::SweepArgs {
        source: args.source,
        analytics: args.analytics,
        seeds: Some(vec![args.seed]),
        steps: args.steps,
        out_dir: path("sweep"),
        out_xyz: true,
        xyz_every: args.xyz_every,
        xyz_include_analytics: true,
        include_curves: true,
        ..Default::default()
    })
    .unwrap();

    let history = |name| {
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(path(name)).unwrap()).unwrap();
        report["curves"]["order_history"].clone()
    };
    let rows = history("run.json");
    assert_eq!(rows, history("sweep/run_c000_s42.json"));
    for file in ["run.xyz", "sweep/run_c000_s42.xyz.gz"] {
        let frames = hive_analytics::read_extended_xyz_frames(&path(file)).unwrap();
        assert_eq!(frames.len(), 3);
        for frame in frames {
            let order = frame.order.unwrap();
            assert!(order.qualified_fraction > 0.0);
            for (kind, value) in frame.snapshot.types.iter().zip(order.per_particle_psi6) {
                if frame.snapshot.species_names[*kind as usize] == "ligand" {
                    assert_eq!(
                        value, 0.0,
                        "ligand must not contribute at step {}",
                        frame.snapshot.step
                    );
                }
            }
            if frame.snapshot.step == 0 {
                assert!((rows[0][1].as_f64().unwrap() - f64::from(order.psi6_global)).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn default_analysis_does_not_relabel_filtered_xyz_as_all_particles() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut run = cpu_run_args(path("small.yml"), 4, path("run.json"));
    run.out_xyz = Some(path("run.xyz"));
    run.xyz_every = Some(1);
    run.xyz_include_analytics = true;
    run.analytics.order_min_neighbors = Some(64);
    cmd_run(run).unwrap();
    let analyze = |threshold| {
        let mut args = base_analyze_args(path("run.xyz"));
        args.include_curves = true;
        args.out_json = Some(path("analysis.json"));
        args.analytics.order_min_neighbors = threshold;
        cmd_analyze(args).unwrap();
        serde_json::from_slice::<serde_json::Value>(&fs::read(path("analysis.json")).unwrap())
            .unwrap()
    };
    let default = analyze(None);
    let explicit = analyze(Some(hive_analytics::DEFAULT_MIN_NEIGHBORS));
    assert_eq!(
        default["curves"]["order_history"],
        explicit["curves"]["order_history"]
    );
    assert_eq!(default["order_parameters"], explicit["order_parameters"]);
    assert!(
        default["order_parameters"]["qualified_fraction"]
            .as_f64()
            .unwrap()
            > 0.0
    );
}

#[test]
fn filtered_analysis_obeys_the_heavy_particle_limit_for_mixing() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("small.yml"), SMALL_TEST_CONFIG_YAML).unwrap();
    let mut run = cpu_run_args(path("small.yml"), 4, path("run.json"));
    run.out_xyz = Some(path("run.xyz"));
    run.xyz_every = Some(1);
    cmd_run(run).unwrap();
    let mut args = base_analyze_args(path("run.xyz"));
    args.out_json = Some(path("analysis.json"));
    args.analytics.max_heavy_particles = Some(8);
    args.analytics.order_min_neighbors = Some(4);
    let analysis = hydrate_analysis_trajectory(&args).unwrap();
    assert!(analysis.hydrated.mixing_history.is_empty());
}
