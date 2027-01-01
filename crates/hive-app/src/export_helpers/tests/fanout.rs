use hive_analytics::{
    compute_thermo, AnalyticsExportConfig, AnalyticsParams, MsdTracker, RunProvenance,
    ThermoHistory,
};
use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

use crate::cli::{AnalyticsCliArgs, WindowFractionArgs};
use crate::export_helpers::{
    resolve_analytics_params, resolve_and_save_materials_csv, ExportFanoutInput, ExportTargets,
    PrecomputedExportObservables, APP_VERSION,
};

#[test]
fn resolve_and_save_materials_csv_handles_precomputed_fallback_and_missing_options() {
    let preset = hive_core::find_preset("18_oled_host_guest").expect("oled preset");
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 48;
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();
    let opts = AnalyticsParams::for_config(&cfg)
        .materials
        .expect("materials opts");

    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir_4.path().to_path_buf();
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let precomputed_path = dir.join("precomputed.csv");
    let fallback_path = dir.join("fallback.csv");
    let missing_opts_path = dir.join("missing_opts.csv");

    let precomputed =
        hive_analytics::materials_morphology(&snap, opts).expect("compute morphology");
    resolve_and_save_materials_csv(&precomputed_path, Some(&precomputed), &snap, None)
        .expect("save precomputed morphology");
    resolve_and_save_materials_csv(&fallback_path, None, &snap, Some(opts))
        .expect("compute and save fallback morphology");

    assert_eq!(
        std::fs::read_to_string(&precomputed_path).expect("read precomputed"),
        std::fs::read_to_string(&fallback_path).expect("read fallback"),
    );

    let err = resolve_and_save_materials_csv(&missing_opts_path, None, &snap, None)
        .expect_err("missing options should error");
    assert!(err.to_string().contains("No particle species available"));
    assert!(!missing_opts_path.exists());
}

#[test]
fn export_targets_writes_all_outputs_and_respects_heavy_particle_guard() {
    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 32;
    let mut sim = CpuSimulation::new(&cfg, 11);
    let mut history = ThermoHistory::new(16);
    let mut msd = MsdTracker::new();
    for i in 0..4 {
        if i > 0 {
            sim.step(3);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
    }
    let final_snap = sim.snapshot();
    let dir = tempfile::tempdir().expect("tempdir");

    // Enforce heavy-particle guard below snapshot particle count (32)
    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = resolve_analytics_params(
        &cfg,
        WindowFractionArgs::default(),
        &AnalyticsCliArgs::default(),
        AnalyticsParams::for_config(&cfg).materials,
    )
    .expect("resolve params");
    export_cfg.params.max_heavy_particles = 8;
    export_cfg.params = export_cfg.params.sanitized();

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 11,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let out_csv = dir.path().join("thermo.csv");
    let out_speeds = dir.path().join("speeds.csv");
    let out_rdf = dir.path().join("rdf.csv");
    let out_msd = dir.path().join("msd.csv");
    let out_clusters = dir.path().join("clusters.csv");
    let out_sq = dir.path().join("sq.csv");
    let out_density = dir.path().join("density.csv");
    let out_materials = dir.path().join("materials.csv");
    let out_json = dir.path().join("summary.json");
    let out_dir = dir.path().join("bundle");

    let targets = ExportTargets {
        out_csv: Some(&out_csv),
        out_speeds: Some(&out_speeds),
        out_rdf: Some(&out_rdf),
        out_msd: Some(&out_msd),
        out_clusters: Some(&out_clusters),
        out_sq: Some(&out_sq),
        out_density: Some(&out_density),
        out_materials: Some(&out_materials),
        out_mixing: None,
        out_json: Some(&out_json),
        out_dir: Some(&out_dir),
    };

    targets
        .write_all(ExportFanoutInput {
            config: &cfg,
            snapshot: &final_snap,
            thermo_history: &history,
            virial: sim.stats().sum_virial,
            msd_history: msd.history(),
            msd_origin_time: Some(msd.origin_time()),
            order_history: &[],
            wall_secs: Some(0.05),
            export_config: &export_cfg,
            provenance,
            precomputed: PrecomputedExportObservables::default(),
        })
        .expect("write_all");

    for p in [
        &out_csv,
        &out_speeds,
        &out_rdf,
        &out_msd,
        &out_clusters,
        &out_sq,
        &out_density,
        &out_materials,
        &out_json,
    ] {
        assert!(p.is_file(), "expected output {}", p.display());
    }
    assert!(out_dir.join("manifest.json").is_file());
    assert!(out_dir.join("summary.json").is_file());

    // Heavy observables were guarded out of summary.json / bundle even though standalone RDF/clusters were written
    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_json).expect("read summary"))
            .expect("parse summary");
    assert!(summary["rdf"].is_null());
    assert!(summary["clusters"].is_null());
    assert!(summary["order_parameters"].is_null());
}
