use super::super::*;
use super::make_live_session;
use crate::studio::bundle::prepare_analytics_only_bundle;
use crate::studio::export_worker::{ExportOutcome, ExportSuccess, RefreshedBundleCache};
use crate::studio::sim_backend::SimulationBackend;

fn deliver(session: &mut StudioSession<MockSimBackend>, step: u64, heavy: bool) {
    let refreshed_bundle = heavy.then(|| {
        let snap =
            MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 16, step);
        RefreshedBundleCache {
            velocity_hist: hive_analytics::compute_velocity_histogram(&snap, 16),
            snapshot: Arc::new(snap),
            rdf: None,
            density_profile: None,
            order: None,
            clusters: None,
            materials: None,
        }
    });
    let result = ExportOutcome {
        kind: if heavy {
            DialogKind::ExportJson
        } else {
            DialogKind::ExportXyz
        },
        sim_epoch: session.sim.sim_epoch().unwrap(),
        path: "export".into(),
        empty_selection_warning: false,
        stats: Some((
            step,
            GpuStatsOut {
                sum_virial: step as f32,
                ..Default::default()
            },
        )),
        refreshed_bundle,
        result: Ok(ExportSuccess::ExportedFile),
    };
    apply_export_outcome(
        result,
        &mut session.state,
        &session.sim,
        &mut session.analytics,
    );
}

#[test]
fn late_exports_do_not_move_stats_back_or_skip_live_history() {
    let mut s = make_live_session(1, 16, true);
    deliver(&mut s, 12, false);
    deliver(&mut s, 8, false);
    assert_eq!(s.analytics.last_stats.sum_virial, 12.);
    assert_eq!(s.analytics.last_committed_step(), Some(1));
    deliver(&mut s, 15, true);
    deliver(&mut s, 10, true);
    assert_eq!(s.analytics.last_stats.sum_virial, 15.);
    assert_eq!(s.analytics.cache.last_heavy_step, Some(15));
    assert_eq!(s.analytics.last_committed_step(), Some(1));
}

#[test]
fn pending_live_export_cannot_replace_saved_study_data() {
    let mut s = make_live_session(1, 16, true);
    crate::studio::startup::apply_analytics_bundle(
        &mut s.state,
        &mut s.analytics,
        prepare_analytics_only_bundle(),
    );
    let generation = s.analytics.cache.velocity_gen;
    let virial = s.analytics.last_stats.sum_virial;
    deliver(&mut s, 17, true);
    assert!(s.analytics.cache.is_analytics_only_bundle());
    assert_eq!(s.analytics.cache.velocity_gen, generation);
    assert_eq!(s.analytics.cache.last_heavy_step, None);
    assert_eq!(s.analytics.last_stats.sum_virial, virial);
}
