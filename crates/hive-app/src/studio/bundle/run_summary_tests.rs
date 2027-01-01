//! Tests for `run_files`-only JSON hydration (with and without embedded `curves`)
//! and UTF-8 sweep summary CSV export.

use std::fs;
use std::path::Path;

use hive_analytics::{ConfigMismatchPolicy, Ensemble, SeriesStats, ThermoPoint, ThermoSummary};
use hive_core::builtin_presets;
use serde_json::json;
use tempfile::TempDir;

use super::fixtures::build_sweep_bundle_opts;
use crate::app_state::StudioState;
use crate::studio::analytics_controller::{AnalyticsController, SelectionCounts};
use crate::studio::bundle::{
    prepare_bundle_run, write_sweep_summary_csv, BundleLoadResult, SweepSummaryExportSnapshot,
};
use crate::studio::io_worker::{DialogKind, DialogOutcome, IoWorker};
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::startup::apply_analytics_bundle;
use crate::ui::analytics_tab::{show_analytics_tab, AnalyticsAction};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::palette::{ModalFocusState, PaletteState};

fn sample_series_stats(mean: f64) -> SeriesStats {
    SeriesStats {
        n: 20,
        mean,
        std: 0.25,
        sem: 0.05,
        inefficiency: 1.5,
        drift: 0.001,
        drift_err: Some(0.01),
        span: 10.0,
        min: mean - 0.5,
        max: mean + 0.5,
    }
}

fn sample_thermo_summary() -> ThermoSummary {
    ThermoSummary {
        temperature: sample_series_stats(1.42),
        kinetic: sample_series_stats(14.2),
        potential: sample_series_stats(-38.5),
        total: sample_series_stats(-24.3),
        pressure: sample_series_stats(12.8),
        ensemble: Ensemble::Nvt,
        cv_per_particle: Some(2.15),
        cv_omitted_reason: None,
        density: None,
    }
}

fn render_analytics_texts(
    state: &mut StudioState,
    analytics: &mut AnalyticsController,
) -> Vec<String> {
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(420.0, 1200.0));
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut analytics.cache,
                SelectionCounts::default(),
            );
        },
    );
    let texts = out
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::epaint::Shape::Text(t) => Some(t.galley.text().to_string()),
            _ => None,
        })
        .collect();
    out.textures_delta.clear();
    texts
}

fn make_studio_state_and_analytics() -> (StudioState, AnalyticsController) {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .expect("studio state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 0);
    let analytics = AnalyticsController::new(&state, snap, hive_gpu::GpuStatsOut::default());
    (state, analytics)
}

#[test]
fn run_files_only_bundle_with_curves_hydrates_thermo_and_renders_stats() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, false, true, true, true);

    let pts: Vec<ThermoPoint> = (0..8)
        .map(|i| ThermoPoint {
            step: i * 10,
            time: i as f64 * 0.1,
            kinetic_energy: 14.0 + (i as f32) * 0.05,
            potential_energy: -38.0 - (i as f32) * 0.05,
            total_energy: -24.0,
            temperature: 1.4 + (i as f32) * 0.01,
            msqv: 2.8,
            pressure: 12.5 + (i as f32) * 0.02,
            per_species_msqv: vec![2.8],
            per_species_counts: vec![32],
            ..Default::default()
        })
        .collect();
    let run_json = json!({
        "schema_version": "1",
        "particle_count": 32,
        "curves": {
            "thermodynamics": pts,
            "order_history": [[0.0, 0.2], [0.5, 0.35]],
        }
    });
    fs::write(
        tmp.path().join("run_c0_s1.json"),
        serde_json::to_string(&run_json).unwrap(),
    )
    .unwrap();

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("load run_files bundle with curves");

    let BundleLoadResult::AnalyticsOnly(prepared) = res else {
        panic!("expected AnalyticsOnly");
    };
    assert!(prepared.bundle.used_saved_thermo);
    assert_eq!(prepared.thermo_history.points().len(), 8);
    assert!(prepared.curves.is_some());

    let (mut state, mut analytics) = make_studio_state_and_analytics();
    apply_analytics_bundle(&mut state, &mut analytics, *prepared);
    assert_eq!(analytics.cache.thermo_history.points().len(), 8);
    assert_eq!(analytics.cache.order_history.len(), 2);
    assert_eq!(analytics.cache.n_particles, 32);

    let texts = render_analytics_texts(&mut state, &mut analytics);
    let missing_msg = UiLang::En.tr(Msg::NotEnoughSamplesYet4Needed);
    assert!(
        !texts.iter().any(|t| t.contains(missing_msg)),
        "expected hydrated curves to populate statistics card, got {texts:?}"
    );
}

#[test]
fn run_files_only_bundle_without_curves_renders_saved_summary_fallback() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, false, true, true, true);

    let summary = sample_thermo_summary();
    let run_json = json!({
        "schema_version": "1",
        "particle_count": 64,
        "thermodynamics": {
            "kinetic_energy": 14.2,
            "potential_energy": -38.5,
            "total_energy": -24.3,
            "temperature": 1.42,
            "msqv": 2.84,
            "pressure": 12.8,
            "samples_recorded": 25
        },
        "statistics": {
            "equilibration_discard": 0.2,
            "ensemble": "nvt",
            "canonical_fluctuations": true,
            "thermo": summary
        }
    });
    fs::write(
        tmp.path().join("run_c0_s1.json"),
        serde_json::to_string(&run_json).unwrap(),
    )
    .unwrap();

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("load run_files bundle without curves");

    let BundleLoadResult::AnalyticsOnly(prepared) = res else {
        panic!("expected AnalyticsOnly");
    };
    assert!(!prepared.bundle.used_saved_thermo);
    assert!(prepared.thermo_history.is_empty());
    let saved = prepared
        .bundle
        .saved_run_summary
        .as_ref()
        .expect("saved_run_summary must be populated");
    assert_eq!(saved.particle_count, 64);
    assert!(saved.thermo_summary.is_some());

    let (mut state, mut analytics) = make_studio_state_and_analytics();
    apply_analytics_bundle(&mut state, &mut analytics, *prepared);

    let texts = render_analytics_texts(&mut state, &mut analytics);
    let missing_msg = UiLang::En.tr(Msg::NotEnoughSamplesYet4Needed);
    let saved_note = UiLang::En.tr(Msg::BundleSavedSummaryNote);
    assert!(
        !texts.iter().any(|t| t.contains(missing_msg)),
        "must not show missing-samples fallback when saved summary exists: {texts:?}"
    );
    assert!(
        texts.iter().any(|t| t.contains(saved_note)),
        "expected saved-summary note in thermo/statistics views: {texts:?}"
    );
}

#[test]
fn sweep_summary_csv_writes_expected_columns_and_rows() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, true, true, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load sweep bundle") else {
        panic!("expected AnalyticsOnly");
    };

    let snapshot =
        SweepSummaryExportSnapshot::from_bundle(&prepared.bundle, Some("potential_energy"))
            .expect("snapshot");
    let csv_path = tmp.path().join("sweep_out.csv");
    write_sweep_summary_csv(&csv_path, &snapshot).expect("write sweep csv");

    let text = fs::read_to_string(&csv_path).expect("read csv");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[0],
        "condition_index,simulation.targetVelocity,observable,mean,sem,rhat,min_n_eff,warning_count"
    );
    assert_eq!(lines.len(), 3);
    assert!(lines[1].starts_with("0,1,potential_energy,-39.95,0.05,"));
    assert!(lines[2].starts_with("1,1.5,potential_energy,-35,"));
}

#[test]
fn sweep_csv_action_maps_to_dialog_and_exports_off_ui_thread() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, true, true, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load sweep bundle") else {
        panic!("expected AnalyticsOnly");
    };

    let (mut state, mut analytics) = make_studio_state_and_analytics();
    apply_analytics_bundle(&mut state, &mut analytics, *prepared);
    let sim = MockSimBackend::new(MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        10,
        0,
    ));

    let kind =
        analytics.handle_analytics_action(&mut state, &sim, AnalyticsAction::SaveSweepSummaryCsv);
    assert_eq!(kind, Some(DialogKind::ExportSweepSummaryCsv));

    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    let mut session = StudioSession {
        state,
        sim,
        camera: crate::studio::camera_controller::CameraController::new(box_arr, is_3d),
        panels: crate::studio::panel_controller::PanelController::default(),
        analytics,
        io: IoWorker::new(),
        palette: PaletteState::default(),
        help_focus: ModalFocusState::default(),
    };
    let ctx = egui::Context::default();
    let out_path = tmp.path().join("worker_sweep.csv");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportSweepSummaryCsv,
            path: out_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drop(session);
    assert_csv_exists_with_rows(&out_path, 3);
}

fn assert_csv_exists_with_rows(path: &Path, expected_lines: usize) {
    let text = fs::read_to_string(path).expect("background worker wrote sweep CSV");
    assert_eq!(text.lines().count(), expected_lines, "CSV:\n{text}");
}

#[test]
fn saved_msd_uses_the_true_origin_and_withholds_unknown_exponents() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("run.json");
    let samples: Vec<_> = (5..=20)
        .map(|lag| {
            json!({
                "time": 500. + f64::from(lag),
                "msd": 6 * lag,
                "diffusion_coeff": 1.0,
                "per_species_msd": [12 * lag],
            })
        })
        .collect();
    for origin in [Some(500.), None, Some(510.)] {
        let mut curves = json!({"msd": samples});
        if let Some(t) = origin {
            curves["msd_origin_time"] = json!(t);
        }
        fs::write(
            &path,
            serde_json::to_vec(&json!({"curves": curves, "is_3d": true})).unwrap(),
        )
        .unwrap();
        let saved = super::super::run_summary::parse_run_summary_bounded(&path, 32).unwrap();
        let (_, mut ctrl) = make_studio_state_and_analytics();
        let cache = &mut ctrl.cache;
        cache.apply_hydrated_run_curves(*saved.curves.unwrap());
        assert!(!cache.msd_tracker.is_initialized());
        // The live viewport is 2D. The saved experiment was 3D.
        let total = cache.diffusion_fit(false, 0.).unwrap();
        let species = cache.per_species_diffusion_fits(&["A".into()], false, 0.)["A"];
        for (fit, expected) in [(total, 1.), (species, 2.)] {
            assert!((fit.d - expected).abs() < 1e-9);
            if origin == Some(500.) {
                assert!((fit.alpha.unwrap() - 1.).abs() < 1e-8, "{fit:?}");
            } else {
                assert_eq!(fit.alpha, None);
            }
        }
    }
}
