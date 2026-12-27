//! Order and clustering options that affect samples taken during a run.

use std::path::Path;

use anyhow::Result;
use hive_analytics::{
    compute_order_metrics_with_options, compute_rdf, dbscan_clusters, AnalyticsParams,
    ClusterOptions, OrderMetrics, OrderOptions, RdfResult, DEFAULT_MIN_NEIGHBORS,
};
use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::Serialize;

use crate::export_helpers::save_xyz;
use crate::orchestration::rdf_first_shell_cutoff;

/// Omit default settings from the checkpoint identity so that runs using them can still resume.
#[derive(Default, Serialize)]
pub(crate) struct FrameAnalysis {
    xyz_clusters: Option<ClusterOptions>,
    #[serde(skip_serializing_if = "is_default_order")]
    pub(super) order: OrderOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    xyz_rdf: Option<(f32, usize)>,
}

fn is_default_order(options: &OrderOptions) -> bool {
    *options == OrderOptions::default()
}

pub(super) fn order_options(params: &AnalyticsParams) -> OrderOptions {
    OrderOptions {
        cutoff: None,
        species_filter: params.order_species_filter.clone(),
        min_neighbors: params.order_min_neighbors.unwrap_or(DEFAULT_MIN_NEIGHBORS),
    }
}

pub(super) fn cluster_options(params: &AnalyticsParams) -> ClusterOptions {
    ClusterOptions {
        species_filter: params.dbscan_species_filter.clone(),
        radius: params.dbscan_radius,
        min_points: params.dbscan_min_points,
    }
}

impl FrameAnalysis {
    pub(crate) fn new(
        cfg: &SimulationConfig,
        params: &AnalyticsParams,
        history: bool,
        xyz: bool,
    ) -> Self {
        let order = if history || xyz {
            order_options(params)
        } else {
            OrderOptions::default()
        };
        let xyz_rdf = if xyz && order.species_filter.is_none() {
            let defaults = AnalyticsParams::for_config(cfg);
            let rdf = (params.rdf_r_max, params.rdf_bins);
            (rdf != (defaults.rdf_r_max, defaults.rdf_bins)).then_some(rdf)
        } else {
            None
        };
        Self {
            xyz_clusters: xyz.then(|| cluster_options(params)),
            order,
            xyz_rdf,
        }
    }

    /// Uses the same order settings for periodic frames and final exports.
    pub(super) fn snapshot_order(
        &self,
        snap: &ParticleSnapshot,
        cfg: &SimulationConfig,
        rdf: Option<&RdfResult>,
    ) -> OrderMetrics {
        let mut options = self.order.clone();
        if options.species_filter.is_none()
            && snap.len() <= hive_analytics::DEFAULT_MAX_HEAVY_PARTICLES
        {
            let computed = self
                .xyz_rdf
                .filter(|_| rdf.is_none())
                .map(|(max, bins)| compute_rdf(snap, cfg, max, bins));
            options.cutoff = rdf_first_shell_cutoff(snap, cfg, rdf.or(computed.as_ref()));
        }
        compute_order_metrics_with_options(snap, &options)
    }

    pub(super) fn save_xyz_frame(
        &self,
        path: &Path,
        snap: &ParticleSnapshot,
        cfg: &SimulationConfig,
        append: bool,
    ) -> Result<()> {
        if let Some(opts) = &self.xyz_clusters {
            let ord = self.snapshot_order(snap, cfg, None);
            let cl = dbscan_clusters(snap, opts);
            save_xyz(path, snap, cfg, Some(&ord), Some(&cl), append)
        } else {
            save_xyz(path, snap, cfg, None, None, append)
        }
    }
}
