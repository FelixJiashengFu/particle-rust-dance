use std::sync::Arc;

use egui::{Pos2, Rect, Vec2};
use hive_analytics::{
    compute_order_metrics, compute_rdf, compute_velocity_histogram, dbscan_clusters,
    ClusterOptions, ConfigMismatchPolicy, MaterialsOptions, MsdPoint, OrderMetrics, ThermoPoint,
};
use hive_core::builtin_presets;
use tempfile::TempDir;

use super::fixtures::build_sweep_bundle;
use super::{prepare_bundle_run, BundleLoadResult, PreparedAnalyticsBundle};
use crate::actions::StudioAction;
use crate::analytics_worker::{
    analyze_materials, AnalyticsWorkerResult, OrderUploadResult, RdfBundle,
};
use crate::app_state::StudioState;
use crate::history::PlaybackMode;
use crate::studio::analytics_controller::{AnalyticsController, SelectionCounts};
use crate::studio::input;
use crate::studio::replay;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::sim_backend::SimulationBackend;
use crate::studio::startup;
use crate::ui::analytics_tab::AnalyticsCache;
use crate::ui::dock::{show_status_bar, StudioLayout};
use crate::ui::i18n::UiLang;

pub(in crate::studio) fn prepare_analytics_only_bundle() -> PreparedAnalyticsBundle {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle");
    let BundleLoadResult::AnalyticsOnly(prepared) = res else {
        panic!("expected AnalyticsOnly result");
    };
    *prepared
}

fn setup_studio() -> (StudioState, MockSimBackend, AnalyticsController) {
    let preset = &builtin_presets()[0];
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 0);
    let sim = MockSimBackend::new(snap.clone());
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    (state, sim, analytics)
}

fn sample_thermo_point(step: u64, time: f64, pressure: f32) -> ThermoPoint {
    ThermoPoint {
        step,
        time,
        kinetic_energy: 1.5,
        potential_energy: -3.0,
        total_energy: -1.5,
        temperature: 1.0,
        msqv: 3.0,
        pressure,
        per_species_msqv: vec![3.0],
        per_species_counts: vec![16],
        ..Default::default()
    }
}

fn button_center(out: &egui::FullOutput, label: &str) -> Option<Pos2> {
    let update = out.platform_output.accesskit_update.as_ref()?;
    update.nodes.iter().find_map(|(_, node)| {
        if node.role() == egui::accesskit::Role::Button && node.label() == Some(label) {
            let b = node.bounds()?;
            Some(Pos2::new(
                ((b.x0 + b.x1) * 0.5) as f32,
                ((b.y0 + b.y1) * 0.5) as f32,
            ))
        } else {
            None
        }
    })
}

fn click_events(pos: Pos2) -> Vec<egui::Event> {
    vec![
        egui::Event::PointerMoved(pos),
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ]
}

#[test]
fn apply_analytics_bundle_clears_stale_non_thermo_caches_and_fits() {
    let (state, _, _) = setup_studio();
    let cfg = state.sim.effective_config();
    let snap0 = MockSimBackend::snapshot_for_config(cfg, 16, 0);
    let mut snap1 = MockSimBackend::snapshot_for_config(cfg, 16, 50);
    snap1.sim_time = 1.0;
    for pos in &mut snap1.positions {
        pos[0] += 0.25;
    }
    let mut snap2 = MockSimBackend::snapshot_for_config(cfg, 16, 100);
    snap2.sim_time = 2.0;
    for pos in &mut snap2.positions {
        pos[0] += 0.5;
    }

    let mut cache = AnalyticsCache::new();
    cache.energy_reference = Some(-10.0);
    cache.push_thermo(sample_thermo_point(10, 0.1, 1.0));
    cache.sample_msd(&snap0);
    cache.sample_msd(&snap1);
    cache.sample_msd(&snap2);
    let _ = cache.diffusion_fit(snap0.is_3d, 0.0);
    let _ = cache.per_species_diffusion_fits(&snap0.species_names, snap0.is_3d, 0.0);

    let rdf = compute_rdf(&snap1, cfg, 5.0, 24);
    cache.set_rdf(rdf, &snap1);
    cache.set_velocity_hist(Some(compute_velocity_histogram(&snap1, 16)));
    cache.set_density(&snap1, 0, 12);
    let ord = compute_order_metrics(&snap1, None);
    cache.set_order(ord, &snap1);
    let clusters = dbscan_clusters(
        &snap1,
        &ClusterOptions {
            radius: 3.0,
            min_points: 2,
            species_filter: None,
        },
    );
    cache.set_clusters(Some(clusters));
    let mat = analyze_materials(&snap1, MaterialsOptions::default()).expect("materials");
    cache.materials = Some(mat.morphology);
    if let Some(Ok(readout)) = mat.mixing {
        cache.record_mixing_sample(&readout.frame, MaterialsOptions::default().cutoff);
    }

    assert!(!cache.msd_tracker.history().is_empty());
    assert!(!cache.order_history.is_empty());
    assert!(cache.velocity_hist.is_some());
    assert!(cache.rdf.is_some());
    assert!(cache.density.is_some());
    assert!(cache.clusters.is_some());
    assert!(cache.materials.is_some());

    let prepared = prepare_analytics_only_bundle();
    let expected_len = prepared.thermo_history.points().len();
    cache.apply_analytics_bundle(prepared.thermo_history, prepared.bundle);

    assert!(cache.is_analytics_only_bundle());
    assert_eq!(cache.thermo_history.points().len(), expected_len);
    assert!(cache.energy_reference.is_none());
    assert!(cache.msd_tracker.history().is_empty());
    assert!(cache.mixing_history.is_empty());
    assert!(cache.order_history.is_empty());
    assert!(cache.order.is_none());
    assert!(cache.velocity_hist.is_none());
    assert!(cache.rdf.is_none());
    assert!(cache.shells.is_none());
    assert!(cache.pair_shells.is_empty());
    assert!(cache.structure.is_none());
    assert!(cache.pair_structure.is_empty());
    assert!(cache.density.is_none());
    assert!(cache.clusters.is_none());
    assert!(cache.materials.is_none());
    assert!(cache.mixing.is_none());
    assert!(cache.diffusion_fit(snap0.is_3d, 0.0).is_none());
    assert!(cache
        .per_species_diffusion_fits(&snap0.species_names, snap0.is_3d, 0.0)
        .is_empty());
}

#[test]
fn detach_analytics_only_bundle_preserves_trajectory_backed_bundles() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), true, true, true);
    let BundleLoadResult::Trajectory(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("load trajectory bundle") else {
        panic!("expected Trajectory result");
    };

    let mut cache = AnalyticsCache::new();
    cache.bundle = prepared.bundle;
    let _ = cache.apply_hydrated_trajectory(prepared.hydrated);
    let count_before = cache.thermo_history.points().len();
    assert!(!cache.is_analytics_only_bundle());
    assert!(!cache.detach_analytics_only_bundle());
    assert!(cache.bundle.is_some());
    assert_eq!(cache.thermo_history.points().len(), count_before);
}

#[test]
fn toggle_play_from_paused_live_detaches_analytics_only_bundle() {
    let (mut state, sim, mut analytics) = setup_studio();
    let prepared = prepare_analytics_only_bundle();
    startup::apply_analytics_bundle(&mut state, &mut analytics, prepared);

    assert!(state.sim.paused);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert!(analytics.cache.is_analytics_only_bundle());

    replay::toggle_play(&mut state, &sim, &mut analytics);

    assert!(!state.sim.paused);
    assert!(!analytics.cache.is_analytics_only_bundle());
    assert!(analytics.cache.thermo_history.is_empty());

    analytics
        .cache
        .push_thermo(sample_thermo_point(50, 0.5, 4.2));
    assert_eq!(analytics.cache.thermo_history.points().len(), 1);
    assert_eq!(analytics.cache.thermo_history.latest().unwrap().step, 50);
}

#[test]
fn step_once_in_live_mode_detaches_analytics_only_bundle_and_records_thermo() {
    let (mut state, sim, mut analytics) = setup_studio();
    let prepared = prepare_analytics_only_bundle();
    startup::apply_analytics_bundle(&mut state, &mut analytics, prepared);

    assert!(analytics.cache.is_analytics_only_bundle());

    input::step_once(&mut state, &sim, &mut analytics);

    assert!(!analytics.cache.is_analytics_only_bundle());
    assert_eq!(analytics.cache.thermo_history.points().len(), 1);
    let recorded = analytics.cache.thermo_history.latest().unwrap();
    assert_eq!(
        recorded.step,
        analytics.cached_snapshot.as_ref().unwrap().step
    );
}

#[test]
fn return_to_live_from_replay_detaches_analytics_only_bundle_without_truncating_it() {
    let (mut state, sim, mut analytics) = setup_studio();
    for i in 1..4u64 {
        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, i * 50);
        analytics.history.push(Arc::new(snap));
    }
    sim.step(150).unwrap();
    replay::seek_to_frame(&mut state, &sim, &mut analytics, 1);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);

    let prepared = prepare_analytics_only_bundle();
    startup::apply_analytics_bundle(&mut state, &mut analytics, prepared);
    assert!(state.sim.is_replaying());
    assert!(analytics.cache.is_analytics_only_bundle());

    replay::return_to_live(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert!(!state.sim.paused);
    assert!(!analytics.cache.is_analytics_only_bundle());
    assert!(
        analytics.cache.thermo_history.is_empty(),
        "bundle thermodynamics must be cleared rather than truncated against replay frame step"
    );

    analytics
        .cache
        .push_thermo(sample_thermo_point(75, 0.75, 2.5));
    assert_eq!(analytics.cache.thermo_history.points().len(), 1);
    assert_eq!(analytics.cache.thermo_history.latest().unwrap().step, 75);
}

#[test]
fn apply_worker_result_ignores_in_flight_writes_while_analytics_only_bundle_active() {
    let (mut state, sim, mut analytics) = setup_studio();
    let snap = Arc::new(MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        16,
        250,
    ));
    let prepared = prepare_analytics_only_bundle();
    let expected_len = prepared.thermo_history.points().len();
    startup::apply_analytics_bundle(&mut state, &mut analytics, prepared);

    let epoch = sim.sim_epoch().unwrap();
    let msd_gen = analytics.bump_msd_gen();
    analytics.cache.materials_pending = Some(epoch);
    let ord = compute_order_metrics(&snap, None);
    let primary = OrderMetrics::values_by_ids(&snap.orig_ids, &ord.per_particle_q6);
    let res = AnalyticsWorkerResult {
        sim_epoch: epoch,
        msd_gen: Some(msd_gen),
        snapshot: Some(Arc::clone(&snap)),
        thermo: Some((sample_thermo_point(250, 2.5, 9.0), 250, snap.len())),
        msd_point: Some(MsdPoint {
            time: 2.5,
            msd: 1.25,
            diffusion_coeff: 0.0,
            per_species_msd: vec![1.25],
            per_species_diffusion: vec![0.0],
        }),
        velocity_hist: Some(compute_velocity_histogram(&snap, 16)),
        rdf: Some(RdfBundle {
            rdf: compute_rdf(&snap, state.sim.effective_config(), 5.0, 24),
            shells: None,
            pair_shells: Default::default(),
            structure: None,
            pair_structure: Default::default(),
        }),
        density: Some(hive_analytics::density_profile(&snap, 0, 12)),
        order: Some(OrderUploadResult {
            order: ord,
            orig_ids: snap.orig_ids.clone(),
            sim_time: snap.sim_time,
            is_3d: snap.is_3d,
            primary_by_orig_id: primary,
        }),
        clusters: Some(dbscan_clusters(
            &snap,
            &ClusterOptions {
                radius: 3.0,
                min_points: 2,
                species_filter: None,
            },
        )),
        materials: Some(analyze_materials(&snap, MaterialsOptions::default())),
    };

    analytics.apply_worker_result(&mut state, &sim, res);

    assert!(analytics.cache.is_analytics_only_bundle());
    assert_eq!(analytics.cache.thermo_history.points().len(), expected_len);
    assert!(analytics.cache.energy_reference.is_none());
    assert!(analytics.cache.msd_tracker.history().is_empty());
    assert!(analytics.cache.velocity_hist.is_none());
    assert!(analytics.cache.rdf.is_none());
    assert!(analytics.cache.density.is_none());
    assert!(analytics.cache.order.is_none());
    assert!(analytics.cache.clusters.is_none());
    assert!(analytics.cache.materials.is_none());
    assert!(analytics.cache.mixing_history.is_empty());
    assert!(analytics.cache.materials_pending.is_none());
}

#[test]
fn status_bar_exposes_resume_live_for_analytics_only_bundle_in_live_mode() {
    let (mut state, _, mut analytics) = setup_studio();
    let prepared = prepare_analytics_only_bundle();
    startup::apply_analytics_bundle(&mut state, &mut analytics, prepared);

    let telemetry = analytics.telemetry(&state, 0, 0.0, 16, SelectionCounts::default());
    assert_eq!(telemetry.timeline.mode, PlaybackMode::Live);
    assert!(telemetry.timeline.analytics_only_bundle);

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
    let layout = StudioLayout::compute(screen, &state.chrome.panels, [1.0, 1.0], None);

    let run = |events: Vec<egui::Event>, t| {
        let mut action = StudioAction::None;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                action = show_status_bar(ui.ctx(), &state, &layout, t).0;
            },
        );
        out.textures_delta.clear();
        (out, action)
    };

    let _ = run(vec![], telemetry);
    let (out, _) = run(vec![], telemetry);
    let resume_pos =
        button_center(&out, "Resume Live").expect("Resume Live button for analytics-only bundle");

    let (_, action) = run(click_events(resume_pos), telemetry);
    assert!(matches!(action, StudioAction::ReturnToLive));

    // Once detached in live mode, Resume Live is no longer shown.
    assert!(analytics.cache.detach_analytics_only_bundle());
    let live_telemetry = analytics.telemetry(&state, 0, 0.0, 16, SelectionCounts::default());
    assert!(!live_telemetry.timeline.analytics_only_bundle);
    let _ = run(vec![], live_telemetry);
    let (out_live, _) = run(vec![], live_telemetry);
    assert!(
        button_center(&out_live, "Resume Live").is_none(),
        "Resume Live should stay hidden in normal live mode"
    );
}
