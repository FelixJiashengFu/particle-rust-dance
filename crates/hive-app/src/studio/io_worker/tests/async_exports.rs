mod ordering;
mod recording;

use super::*;
use crate::export_helpers::selection::ExportSelectionContext;
use crate::export_helpers::{build_studio_export_bundle, save_xyz};
use crate::studio::sim_backend::SimulationBackend;
use hive_core::RuntimeOverrides;

pub(super) fn make_live_session(
    step: u64,
    n: usize,
    fail_readbacks: bool,
) -> StudioSession<MockSimBackend> {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), n, step);
    let sim = MockSimBackend::new(snap.clone()).with_failing_readbacks(fail_readbacks);
    let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    make_session(state, sim, analytics)
}

#[test]
fn paused_and_replay_exports_reuse_cached_snapshot_without_readback() {
    let mut session = make_live_session(12, 16, true);
    session.state.sim.paused = true;
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    for (kind, name) in [
        (DialogKind::ExportXyz, "paused.xyz"),
        (DialogKind::ExportTrajectoryXyz, "paused_traj.xyz"),
        (DialogKind::ExportJson, "paused.json"),
        (DialogKind::ExportBundle, "paused_bundle"),
    ] {
        let path = dir.path().join(name);
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(
            session.sim.readback_requests().0,
            0,
            "{kind:?} should reuse paused cached_snapshot without GPU readback"
        );
        assert!(!session.io.has_pending_readback_exports());
        drain_exports_for_test(&mut session, &ctx);
        assert!(
            path.exists(),
            "expected {kind:?} output at {}",
            path.display()
        );
    }

    // Replay mode also reuses the current replay frame without issuing GPU readbacks.
    session.state.sim.paused = false;
    session.state.sim.enter_replay();
    let replay_out = dir.path().join("replay.xyz");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: replay_out.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.sim.readback_requests().0, 0);
    drain_exports_for_test(&mut session, &ctx);
    assert!(replay_out.exists());
}

#[test]
fn live_snapshot_exports_use_async_readback_without_blocking_readback() {
    // Fail any synchronous readback_snapshot() call to prove only async readbacks are used.
    let mut session = make_live_session(20, 12, true);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let current = MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 12, 20);

    for (kind, name) in [
        (DialogKind::ExportXyz, "live.xyz"),
        (DialogKind::ExportJson, "live.json"),
        (DialogKind::ExportBundle, "live_bundle"),
    ] {
        let path = dir.path().join(name);
        let before_reqs = session.sim.readback_requests().0;
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(session.sim.readback_requests().0, before_reqs + 1);
        assert!(session.io.has_pending_readback_exports());

        let raw = raw_readback_from_snapshot(
            &current,
            session.sim.current_buffer_generation(),
            GpuStatsOut::default(),
        );
        session.sim.enqueue_async_snapshot(raw);
        drain_exports_for_test(&mut session, &ctx);
        assert!(
            path.exists(),
            "expected {kind:?} output at {}",
            path.display()
        );
    }
}

#[test]
fn export_outputs_match_sync_reference_byte_for_byte() {
    let mut session = make_live_session(7, 16, false);
    session.state.sim.paused = true;
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    // 1. Extended XYZ parity.
    let async_xyz = dir.path().join("async.xyz");
    let sync_xyz = dir.path().join("sync.xyz");
    let snap = session.analytics.cached_snapshot.clone().unwrap();
    let order = hive_analytics::compute_order_metrics(&snap, None);
    let clusters = ExportSelectionContext::from_state(&session.state).clusters(&snap);
    session.analytics.cache.set_clusters(Some(clusters.clone()));
    save_xyz(
        &sync_xyz,
        &snap,
        session.state.sim.effective_config(),
        Some(&order),
        Some(&clusters),
        false,
    )
    .unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: async_xyz.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert_eq!(
        std::fs::read(&async_xyz).unwrap(),
        std::fs::read(&sync_xyz).unwrap(),
        "ExportXyz output must match synchronous save_xyz byte-for-byte"
    );

    // 2. JSON summary and Bundle parity.
    let ref_bundle = build_studio_export_bundle(
        &session.state,
        &session.analytics.cache,
        &snap,
        session.analytics.last_stats.sum_virial,
        "gpu",
        false,
    );
    let sync_json = dir.path().join("sync.json");
    let async_json = dir.path().join("async.json");
    ref_bundle.write_summary_json(&sync_json).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: async_json.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert_eq!(
        std::fs::read(&async_json).unwrap(),
        std::fs::read(&sync_json).unwrap(),
        "ExportJson output must match synchronous write_summary_json byte-for-byte"
    );

    let sync_bundle_dir = dir.path().join("sync_bundle");
    let async_bundle_dir = dir.path().join("async_bundle");
    ref_bundle.write_bundle_dir(&sync_bundle_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportBundle,
            path: async_bundle_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);

    let mut sync_entries: Vec<String> = std::fs::read_dir(&sync_bundle_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let mut async_entries: Vec<String> = std::fs::read_dir(&async_bundle_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    sync_entries.sort();
    async_entries.sort();
    assert_eq!(async_entries, sync_entries);
    for file in &sync_entries {
        assert_eq!(
            std::fs::read(async_bundle_dir.join(file)).unwrap(),
            std::fs::read(sync_bundle_dir.join(file)).unwrap(),
            "bundle file {file} must match byte-for-byte"
        );
    }
}

#[test]
fn stale_sim_epoch_does_not_overwrite_analytics_cache() {
    let mut session = make_live_session(5, 16, false);
    session.state.sim.paused = true;
    session.analytics.cache.rdf = None;
    assert!(session.analytics.cache.rdf.is_none());

    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stale_epoch.json");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    // Advance sim_epoch before polling the export outcome.
    let cfg = session.state.sim.effective_config().clone();
    let _ = session
        .sim
        .reload_config(&cfg, &RuntimeOverrides::default(), 1)
        .unwrap();
    assert_eq!(session.sim.sim_epoch().unwrap(), 1);

    drain_exports_for_test(&mut session, &ctx);
    assert!(path.exists());
    assert!(
        session.analytics.cache.rdf.is_none(),
        "stale sim_epoch export must not overwrite analytics cache"
    );
}

#[test]
fn older_same_epoch_export_does_not_overwrite_live_stats_cache_or_order_history() {
    let mut session = make_live_session(10, 16, true);
    let newer_snap = session.analytics.cached_snapshot.clone().unwrap();
    let newer_stats = GpuStatsOut {
        sum_virial: 99.5,
        ..Default::default()
    };
    session.analytics.last_stats = newer_stats;
    session.analytics.cache.last_heavy_step = Some(10);
    let expected_order_history = vec![[0.0, 0.25], [newer_snap.sim_time, 0.75]];
    session.analytics.cache.order_history = expected_order_history.clone();

    let before_vel_gen = session.analytics.cache.velocity_gen;
    let before_rdf_gen = session.analytics.cache.rdf_gen;
    let before_order_gen = session.analytics.cache.order_gen;
    let before_density_gen = session.analytics.cache.density_gen;
    let before_cluster_gen = session.analytics.cache.cluster_gen;

    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("delayed_same_epoch.json");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );

    // Deliver a delayed readback from an earlier step in the same sim_epoch.
    let older_snap =
        MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 16, 5);
    let older_stats = GpuStatsOut {
        sum_virial: 11.25,
        ..Default::default()
    };
    let raw = raw_readback_from_snapshot(
        &older_snap,
        session.sim.current_buffer_generation(),
        older_stats,
    );
    session.sim.enqueue_async_snapshot(raw);
    drain_exports_for_test(&mut session, &ctx);

    assert!(path.exists(), "delayed export must still write its output");
    assert_eq!(
        session.state.chrome.toasts.last().map(|t| t.kind),
        Some(ToastKind::Success),
        "delayed export must still emit its completion toast"
    );
    assert_eq!(
        session.analytics.last_stats.sum_virial, newer_stats.sum_virial,
        "older same-epoch export must not overwrite newer last_stats"
    );
    assert_eq!(session.analytics.last_committed_step(), Some(10));
    assert_eq!(session.analytics.cache.last_heavy_step, Some(10));
    assert_eq!(
        session.analytics.cache.order_history, expected_order_history,
        "older same-epoch export must not clear or roll back order_history"
    );
    assert_eq!(session.analytics.cache.velocity_gen, before_vel_gen);
    assert_eq!(session.analytics.cache.rdf_gen, before_rdf_gen);
    assert_eq!(session.analytics.cache.order_gen, before_order_gen);
    assert_eq!(session.analytics.cache.density_gen, before_density_gen);
    assert_eq!(session.analytics.cache.cluster_gen, before_cluster_gen);
}

#[test]
fn older_export_blocked_by_last_heavy_step_even_ahead_of_committed_step() {
    let mut session = make_live_session(5, 16, true);
    let heavy_snap =
        MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 16, 10);
    session.analytics.cache.last_heavy_step = Some(10);
    let expected_order_history = vec![[0.0, 0.25], [heavy_snap.sim_time, 0.8]];
    session.analytics.cache.order_history = expected_order_history.clone();
    let before_rdf_gen = session.analytics.cache.rdf_gen;
    let before_order_gen = session.analytics.cache.order_gen;

    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("behind_heavy_watermark.json");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );

    // Step 7 is ahead of last_committed_step (5) but behind last_heavy_step (10).
    let mid_snap = MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 16, 7);
    let raw = raw_readback_from_snapshot(
        &mid_snap,
        session.sim.current_buffer_generation(),
        GpuStatsOut::default(),
    );
    session.sim.enqueue_async_snapshot(raw);
    drain_exports_for_test(&mut session, &ctx);

    assert!(path.exists());
    assert_eq!(session.analytics.cache.last_heavy_step, Some(10));
    assert_eq!(
        session.analytics.cache.order_history,
        expected_order_history
    );
    assert_eq!(session.analytics.cache.rdf_gen, before_rdf_gen);
    assert_eq!(session.analytics.cache.order_gen, before_order_gen);
}

#[test]
fn same_step_paused_export_hydrates_missing_analytics_cache_fields() {
    let mut session = make_live_session(5, 16, true);
    session.state.sim.paused = true;
    let snap = session.analytics.cached_snapshot.clone().unwrap();
    session.analytics.cache.rdf = None;
    session.analytics.cache.order = None;
    session.analytics.cache.last_heavy_step = None;
    let existing_history = vec![[0.0, 0.2], [snap.sim_time, 0.6]];
    session.analytics.cache.order_history = existing_history.clone();
    assert_eq!(session.analytics.last_committed_step(), Some(5));

    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paused_same_step.json");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);

    assert!(path.exists());
    assert!(
        session.analytics.cache.rdf.is_some(),
        "same-step paused export should hydrate missing RDF"
    );
    assert!(
        session.analytics.cache.order.is_some(),
        "same-step paused export should hydrate missing order metrics"
    );
    assert_eq!(session.analytics.cache.last_heavy_step, Some(5));
    assert_eq!(
        session.analytics.cache.order_history, existing_history,
        "same-step hydration must preserve existing order_history at the same sim_time"
    );
    assert_eq!(session.analytics.last_committed_step(), Some(5));
}

#[test]
fn duplicate_dialog_kind_is_blocked_while_export_is_pending() {
    let mut session = make_live_session(3, 8, true);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dup.xyz");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.io.is_export_pending(DialogKind::ExportXyz));
    assert!(
        !session
            .io
            .open_dialog(DialogKind::ExportXyz, &ctx, UiLang::En),
        "duplicate ExportXyz dialog must be blocked while export is pending"
    );

    let current = MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 8, 3);
    let raw = raw_readback_from_snapshot(
        &current,
        session.sim.current_buffer_generation(),
        GpuStatsOut::default(),
    );
    session.sim.enqueue_async_snapshot(raw);
    drain_exports_for_test(&mut session, &ctx);
    assert!(!session.io.is_export_pending(DialogKind::ExportXyz));
    assert!(path.exists());
}

#[test]
fn save_png_and_csv_dispatch_asynchronously() {
    let mut session = make_live_session(4, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    let png_path = dir.path().join("shot.png");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SavePng,
            path: png_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, size| Ok(vec![128u8; (size[0] * size[1] * 4) as usize]),
    );
    let csv_path = dir.path().join("telemetry.csv");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportCsv,
            path: csv_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert!(png_path.exists());
    assert!(csv_path.exists());
    let decoded = image::open(&png_path).unwrap().to_rgba8();
    assert_eq!(decoded.dimensions(), (1920, 1080));
}
