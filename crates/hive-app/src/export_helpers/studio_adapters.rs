#[cfg(test)]
use hive_analytics::AnalyticsExportBundle;
use hive_analytics::{
    AnalyticsExportConfig, AnalyticsParams, ClusterResult, OrderMetrics, PlotBrushProvenance,
    RunProvenance, ScalarFilterProvenance, SelectionProvenance, SlabSliceProvenance,
    DEFAULT_MAX_HEAVY_PARTICLES, DEFAULT_MIN_NEIGHBORS,
};
use hive_core::ParticleSnapshot;

use crate::app_state::{
    ActivePlotBrush, AnalyticsSimState, AnalyticsUiState, SimConfigState, StudioState,
};
use crate::choices::ColorModeChoice;
#[cfg(test)]
use crate::studio::export_worker::{build_bundle_from_context, BundleExportContext};
use crate::studio::viewport_controller::ViewportController;
#[cfg(test)]
use crate::ui::analytics_tab::AnalyticsCache;

use super::APP_VERSION;

/// Builds an [`AnalyticsExportConfig`] matching the current GUI Analytics tab controls.
pub fn export_config_from_ui(
    ui: &AnalyticsUiState,
    sim: &AnalyticsSimState,
    include_curves: bool,
) -> AnalyticsExportConfig {
    let round4 = |v: f32| ((v as f64) * 10_000.0).round() / 10_000.0;
    AnalyticsExportConfig {
        params: AnalyticsParams {
            stats_discard: round4(ui.stats_discard),
            msd_fit_skip: round4(ui.msd_fit_skip),
            rdf_r_max: sim.rdf_r_max,
            rdf_bins: ui.rdf_bins,
            sq_q_points: 140,
            density_axis: sim.density_axis,
            density_bins: ui.density_bins,
            velocity_bins: ui.velocity_bins.max(8),
            dbscan_radius: sim.dbscan_radius,
            dbscan_min_points: sim.dbscan_min_points,
            dbscan_species_filter: sim.dbscan_species.map(|idx| vec![idx as u32]),
            order_species_filter: sim.order_species.map(|idx| vec![idx as u32]),
            order_min_neighbors: (sim.order_min_neighbors != DEFAULT_MIN_NEIGHBORS)
                .then_some(sim.order_min_neighbors),
            max_heavy_particles: DEFAULT_MAX_HEAVY_PARTICLES,
            materials: Some(sim.materials),
            materials_pairs: Vec::new(),
        }
        .sanitized(),
        include_curves,
        csv_comment_headers: false,
    }
}

/// Builds [`RunProvenance`] from the current interactive [`SimConfigState`].
pub fn provenance_from_studio(
    sim: &SimConfigState,
    export_config: &AnalyticsExportConfig,
    backend: &str,
    kinetic_only_pressure_through_step: Option<u64>,
) -> RunProvenance {
    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: sim.seed,
        preset_id: sim.active_preset_id.clone(),
        config_path: sim
            .active_file_path
            .as_ref()
            .map(|p| p.display().to_string()),
        dt: sim.effective_config().simulation.dt,
        backend: backend.to_string(),
        annealing: sim.annealing_enabled,
        overrides: sim.overrides().clone(),
        analytics_params: export_config.params.clone(),
    });
    provenance.kinetic_only_pressure_through_step = kinetic_only_pressure_through_step;
    provenance
}

/// Collects snapshot indices matching the active visual filters, slab slices, and plot brush.
pub fn selection_indices_for_snapshot(
    state: &StudioState,
    snapshot: &ParticleSnapshot,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
) -> Vec<usize> {
    let vis = ViewportController::build_visual_options_for_state(state, 1.0, None, clusters);
    let clusters_by_orig_id = clusters.map(|c| c.assignments_by_orig_id.as_slice());
    let order_slice = order.map(|o| {
        if snapshot.is_3d {
            o.per_particle_q6.as_slice()
        } else {
            o.per_particle_psi6.as_slice()
        }
    });
    (0..snapshot.len())
        .filter(|&idx| {
            let order_val = order_slice.and_then(|s| s.get(idx).copied());
            vis.matches_active_selection(snapshot, idx, order_val, clusters_by_orig_id)
        })
        .collect()
}

/// Captures active filter, slab slice, and linked plot-brush criteria for subset export provenance.
pub fn selection_provenance_from_studio(
    state: &StudioState,
    matched_particles: usize,
    total_particles: usize,
) -> SelectionProvenance {
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let species = &state.sim.effective_config().particles;
    let visible_species = state.filters.any_species_hidden(species.len()).then(|| {
        species
            .iter()
            .enumerate()
            .filter(|&(idx, _)| state.filters.is_species_visible(idx))
            .map(|(_, sp)| sp.name.clone())
            .collect()
    });
    let scalar_filter =
        (state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off).then(|| {
            ScalarFilterProvenance {
                mode: match state.filters.scalar_filter_mode {
                    hive_gpu::ScalarFilterMode::Off => "off",
                    hive_gpu::ScalarFilterMode::Hide => "hide",
                    hive_gpu::ScalarFilterMode::Dim => "dim",
                }
                .to_string(),
                metric: match state.filters.scalar_filter_metric {
                    ColorModeChoice::Type => "species",
                    ColorModeChoice::Speed => "speed",
                    ColorModeChoice::Force => "force",
                    ColorModeChoice::Energy => "potential_energy",
                    ColorModeChoice::Neighbors => "neighbors",
                    ColorModeChoice::Cluster => "cluster",
                    ColorModeChoice::Order => "order_param",
                }
                .to_string(),
                min: state.filters.scalar_filter_min,
                max: state.filters.scalar_filter_max,
            }
        });
    let slab_mask = state.filters.slab_axis_mask(is_3d);
    let slab_slices = (slab_mask != 0).then(|| {
        let axis_names = ["X", "Y", "Z"];
        (0..if is_3d { 3 } else { 2 })
            .filter(|&axis| (slab_mask & (1u32 << axis)) != 0)
            .map(|axis| SlabSliceProvenance {
                axis: axis_names[axis].to_string(),
                min: state.filters.slab_min[axis],
                max: state.filters.slab_max[axis],
            })
            .collect()
    });
    let plot_brush = state.analytics_sim.active_brush.map(|b| match b {
        ActivePlotBrush::Velocity { min, max } => PlotBrushProvenance {
            kind: "velocity".to_string(),
            axis: None,
            min: min.min(max),
            max: min.max(max),
        },
        ActivePlotBrush::ClusterSize { min_size, max_size } => PlotBrushProvenance {
            kind: "cluster_size".to_string(),
            axis: None,
            min: min_size.min(max_size),
            max: min_size.max(max_size),
        },
        ActivePlotBrush::Density { axis, min, max } => PlotBrushProvenance {
            kind: "density".to_string(),
            axis: Some(
                match axis {
                    0 => "X",
                    1 => "Y",
                    _ => "Z",
                }
                .to_string(),
            ),
            min: min.min(max),
            max: min.max(max),
        },
    });
    SelectionProvenance {
        scope: "active_selection".to_string(),
        matched_particles,
        total_particles,
        visible_species,
        scalar_filter,
        hide_cluster_noise: state.filters.hide_cluster_noise.then_some(true),
        isolate_cluster_id: state.filters.isolate_cluster_id,
        slab_slices,
        plot_brush,
    }
}

/// Builds a complete [`AnalyticsExportBundle`] from GUI state and cache, refreshing any
/// missing or stale observables on demand (even when the Analytics tab is closed).
#[cfg(test)]
pub fn build_studio_export_bundle(
    state: &StudioState,
    cache: &AnalyticsCache,
    snapshot: &ParticleSnapshot,
    virial: f32,
    backend: &str,
    include_curves: bool,
) -> AnalyticsExportBundle {
    let ctx = BundleExportContext::from_studio(state, cache, virial);
    build_bundle_from_context(&ctx, snapshot, virial, backend, include_curves)
}
