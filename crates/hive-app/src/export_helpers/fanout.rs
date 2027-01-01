use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use hive_analytics::mixing::MixingFrame;
use hive_analytics::{
    compute_rdf, compute_velocity_histogram, dbscan_clusters, density_profile, number_density,
    pair_structure_factors, structure_factor, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsExportPipeline, CachedObservables, ClusterOptions, ClusterResult, DensityProfile,
    MaterialMorphology, MaterialsOptions, MsdPoint, OrderMetrics, RdfResult, RunProvenance,
    StructureFactor, ThermoHistory, VelocityHistogram,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::cli::{AnalyzeArgs, RunArgs};
use crate::headless::Failures;

use super::mixing;
use super::writers::{
    save_clusters_csv, save_density_profile_csv, save_msd_csv, save_rdf_csv,
    save_structure_factor_csv_with_pairs, save_thermo_csv, save_velocity_csv,
};

/// Optional precomputed observables supplied to [`ExportTargets::write_all`].
///
/// Any requested standalone observable not already present is computed on demand using
/// `export_config.params`. When building the analytics bundle (`--out-json` / `--out-dir`),
/// heavy observables (`rdf`, `structure_factor`, `order`, `clusters`) are only forwarded to
/// [`AnalyticsExportPipeline::build`] when `snapshot.len() <= export_config.params.max_heavy_particles`.
#[derive(Default)]
pub struct PrecomputedExportObservables<'a> {
    pub velocity_hist: Option<&'a VelocityHistogram>,
    pub rdf: Option<&'a RdfResult>,
    pub structure_factor: Option<&'a StructureFactor>,
    pub pair_structure_factors: Option<&'a BTreeMap<String, StructureFactor>>,
    pub density_profile: Option<&'a DensityProfile>,
    pub order: Option<&'a OrderMetrics>,
    pub clusters: Option<&'a ClusterResult>,
    pub mixing: Option<&'a MixingFrame>,
}

/// Inputs shared by the `run`, `analyze`, and `trajectory bundle` exports.
pub struct ExportFanoutInput<'a> {
    pub config: &'a SimulationConfig,
    pub snapshot: &'a ParticleSnapshot,
    pub thermo_history: &'a ThermoHistory,
    pub virial: f32,
    pub msd_history: &'a [MsdPoint],
    pub msd_origin_time: Option<f64>,
    pub order_history: &'a [[f64; 2]],
    pub wall_secs: Option<f64>,
    pub export_config: &'a AnalyticsExportConfig,
    pub provenance: RunProvenance,
    pub precomputed: PrecomputedExportObservables<'a>,
}

/// Shared standalone CSV, summary JSON, materials CSV, and bundle directory targets
/// across `run`, `analyze`, and `trajectory bundle`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExportTargets<'a> {
    pub out_csv: Option<&'a Path>,
    pub out_speeds: Option<&'a Path>,
    pub out_rdf: Option<&'a Path>,
    pub out_msd: Option<&'a Path>,
    pub out_clusters: Option<&'a Path>,
    pub out_sq: Option<&'a Path>,
    pub out_density: Option<&'a Path>,
    pub out_materials: Option<&'a Path>,
    pub out_mixing: Option<&'a Path>,
    pub out_json: Option<&'a Path>,
    pub out_dir: Option<&'a Path>,
}

#[derive(Default)]
struct ComputedStandaloneObservables {
    velocity_hist: Option<VelocityHistogram>,
    rdf: Option<RdfResult>,
    clusters: Option<ClusterResult>,
    structure_factor: Option<StructureFactor>,
    density_profile: Option<DensityProfile>,
}

impl<'a> ExportTargets<'a> {
    pub fn from_run_args(args: &'a RunArgs) -> Self {
        Self {
            out_csv: args.out_csv.as_deref(),
            out_speeds: args.out_speeds.as_deref(),
            out_rdf: args.out_rdf.as_deref(),
            out_msd: args.out_msd.as_deref(),
            out_clusters: args.out_clusters.as_deref(),
            out_sq: args.out_sq.as_deref(),
            out_density: args.out_density.as_deref(),
            out_materials: args.out_materials.as_deref(),
            out_mixing: args.out_mixing.as_deref(),
            out_json: args.out_json.as_deref(),
            out_dir: args.out_dir.as_deref(),
        }
    }

    pub fn from_analyze_args(args: &'a AnalyzeArgs) -> Self {
        Self {
            out_csv: args.out_csv.as_deref(),
            out_speeds: args.out_speeds.as_deref(),
            out_rdf: args.out_rdf.as_deref(),
            out_msd: args.out_msd.as_deref(),
            out_clusters: args.out_clusters.as_deref(),
            out_sq: args.out_sq.as_deref(),
            out_density: args.out_density.as_deref(),
            out_materials: args.out_materials.as_deref(),
            out_mixing: args.out_mixing.as_deref(),
            out_json: args.out_json.as_deref(),
            out_dir: args.out_dir.as_deref(),
        }
    }

    pub fn needs_bundle(&self) -> bool {
        self.out_json.is_some() || self.out_dir.is_some()
    }

    /// Writes all requested standalone CSVs, summary JSON, bundle directory, and materials CSV,
    /// computing missing standalone observables on demand and enforcing `max_heavy_particles`
    /// identically for bundle exports. A failed one does not stop the others.
    pub fn write_all(&self, input: ExportFanoutInput<'_>) -> Result<()> {
        let mut failures = Failures::default();
        let computed = self.write_standalone_csvs(&input, &mut failures);

        let snapshot = input.snapshot;
        let materials_opts = input.export_config.params.materials;
        let precomputed_mixing = input.precomputed.mixing;

        let (bundle_materials, bundle_mixing) = if self.needs_bundle() {
            self.write_bundle(input, &computed, &mut failures)
        } else {
            (None, None)
        };

        let mixing_ref = precomputed_mixing.or(bundle_mixing.as_ref());
        self.write_materials_and_mixing(
            snapshot,
            materials_opts,
            bundle_materials.as_ref(),
            mixing_ref,
            &mut failures,
        );

        failures.into_result()
    }

    fn write_standalone_csvs(
        &self,
        input: &ExportFanoutInput<'_>,
        failures: &mut Failures,
    ) -> ComputedStandaloneObservables {
        let params = &input.export_config.params;
        let mut computed = ComputedStandaloneObservables::default();

        if let Some(csv_path) = self.out_csv {
            let names = input.config.species_names();
            let result = save_thermo_csv(csv_path, input.thermo_history, &names);
            failures.finish("Thermodynamics CSV", csv_path, result);
        }

        computed.velocity_hist = (self.out_speeds.is_some()
            && input.precomputed.velocity_hist.is_none())
        .then(|| compute_velocity_histogram(input.snapshot, params.velocity_bins));
        if let Some(speeds_path) = self.out_speeds {
            if let Some(vh) = input
                .precomputed
                .velocity_hist
                .or(computed.velocity_hist.as_ref())
            {
                let result = save_velocity_csv(speeds_path, vh);
                failures.finish("Speed Distribution CSV", speeds_path, result);
            }
        }

        let need_rdf = self.out_rdf.is_some() || self.out_sq.is_some();
        computed.rdf = (need_rdf && input.precomputed.rdf.is_none()).then(|| {
            compute_rdf(
                input.snapshot,
                input.config,
                params.rdf_r_max,
                params.rdf_bins,
            )
        });
        let rdf_ref = input.precomputed.rdf.or(computed.rdf.as_ref());
        if let Some(rdf_path) = self.out_rdf {
            if let Some(rdf) = rdf_ref {
                failures.finish("RDF CSV", rdf_path, save_rdf_csv(rdf_path, rdf));
            }
        }

        if let Some(msd_path) = self.out_msd {
            let names = input.config.species_names();
            let result = save_msd_csv(msd_path, input.msd_history, &names);
            failures.finish("MSD CSV", msd_path, result);
        }

        computed.clusters = (self.out_clusters.is_some() && input.precomputed.clusters.is_none())
            .then(|| {
                let opts = ClusterOptions {
                    species_filter: params.dbscan_species_filter.clone(),
                    radius: params.dbscan_radius,
                    min_points: params.dbscan_min_points,
                };
                dbscan_clusters(input.snapshot, &opts)
            });
        if let Some(clusters_path) = self.out_clusters {
            if let Some(cl) = input.precomputed.clusters.or(computed.clusters.as_ref()) {
                let result = save_clusters_csv(clusters_path, cl);
                failures.finish("Clusters CSV", clusters_path, result);
            }
        }

        computed.structure_factor = self.write_structure_factor_csv(input, rdf_ref, failures);
        computed.density_profile = self.write_density_profile_csv(input, failures);

        computed
    }

    fn write_structure_factor_csv(
        &self,
        input: &ExportFanoutInput<'_>,
        rdf_ref: Option<&RdfResult>,
        failures: &mut Failures,
    ) -> Option<StructureFactor> {
        let sq_path = self.out_sq?;
        let params = &input.export_config.params;

        let owned_sq = if input.precomputed.structure_factor.is_none() {
            let rho = number_density(input.snapshot);
            rdf_ref.and_then(|rdf| {
                structure_factor(
                    &rdf.r_bins,
                    &rdf.total_gr,
                    rho,
                    input.snapshot.is_3d,
                    params.sq_q_points,
                )
            })
        } else {
            None
        };
        let sq_ref = input.precomputed.structure_factor.or(owned_sq.as_ref());

        let owned_pair_sq = if input.precomputed.pair_structure_factors.is_none() {
            rdf_ref.map(|rdf| {
                pair_structure_factors(rdf, input.snapshot, Some(input.config), params.sq_q_points)
            })
        } else {
            None
        };
        let empty_pair_sq = BTreeMap::new();
        let pair_sq_ref = input
            .precomputed
            .pair_structure_factors
            .or(owned_pair_sq.as_ref())
            .unwrap_or(&empty_pair_sq);

        let empty = StructureFactor {
            q: Vec::new(),
            s: Vec::new(),
            peak: None,
        };
        let result =
            save_structure_factor_csv_with_pairs(sq_path, sq_ref.unwrap_or(&empty), pair_sq_ref);
        failures.finish("Structure Factor CSV", sq_path, result);
        owned_sq
    }

    fn write_density_profile_csv(
        &self,
        input: &ExportFanoutInput<'_>,
        failures: &mut Failures,
    ) -> Option<DensityProfile> {
        let density_path = self.out_density?;
        let params = &input.export_config.params;

        let owned_density = if input.precomputed.density_profile.is_none() {
            density_profile(input.snapshot, params.density_axis, params.density_bins)
        } else {
            None
        };
        let density_ref = input.precomputed.density_profile.or(owned_density.as_ref());

        let empty = DensityProfile {
            axis: params.density_axis,
            centers: Vec::new(),
            total: Vec::new(),
            per_species: Vec::new(),
            segregation: 0.0,
        };
        let result = save_density_profile_csv(density_path, density_ref.unwrap_or(&empty));
        failures.finish("Density Profile CSV", density_path, result);
        owned_density
    }

    fn write_bundle(
        &self,
        input: ExportFanoutInput<'_>,
        computed: &ComputedStandaloneObservables,
        failures: &mut Failures,
    ) -> (Option<MaterialMorphology>, Option<MixingFrame>) {
        let params = &input.export_config.params;
        let heavy_allowed = input.snapshot.len() <= params.max_heavy_particles;
        let velocity_ref = input
            .precomputed
            .velocity_hist
            .or(computed.velocity_hist.as_ref());
        let density_ref = input
            .precomputed
            .density_profile
            .or(computed.density_profile.as_ref());
        let rdf_ref = input.precomputed.rdf.or(computed.rdf.as_ref());
        let sq_ref = input
            .precomputed
            .structure_factor
            .or(computed.structure_factor.as_ref());
        let clusters_ref = input.precomputed.clusters.or(computed.clusters.as_ref());

        let cached = CachedObservables {
            step: Some(input.snapshot.step),
            velocity_hist: velocity_ref,
            density_profile: density_ref,
            rdf: heavy_allowed.then_some(rdf_ref).flatten(),
            structure_factor: heavy_allowed.then_some(sq_ref).flatten(),
            order: heavy_allowed.then_some(input.precomputed.order).flatten(),
            clusters: heavy_allowed.then_some(clusters_ref).flatten(),
            materials: None,
            mixing: heavy_allowed.then_some(input.precomputed.mixing).flatten(),
            bonds: None,
        };
        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: input.config,
            snapshot: input.snapshot,
            thermo_history: Some(input.thermo_history),
            virial: Some(input.virial),
            msd_history: Some(input.msd_history),
            msd_origin_time: input.msd_origin_time,
            order_history: Some(input.order_history),
            wall_secs: input.wall_secs,
            export_config: input.export_config.clone(),
            provenance: input.provenance,
            cached,
            force_recompute: false,
        });
        if let Some(json_path) = self.out_json {
            let result = bundle.write_summary_json(json_path);
            failures.finish("Summary JSON", json_path, result);
        }
        if let Some(out_dir) = self.out_dir {
            let written = bundle.write_bundle_dir(out_dir);
            let files = written.as_ref().map_or(0, |manifest| manifest.files.len());
            let what = format!("Analytics Bundle ({files} files)");
            failures.finish(&what, out_dir, written.map(drop));
        }
        (bundle.materials, bundle.mixing)
    }

    fn write_materials_and_mixing(
        &self,
        snapshot: &ParticleSnapshot,
        materials_opts: Option<MaterialsOptions>,
        bundle_materials: Option<&MaterialMorphology>,
        mixing_ref: Option<&MixingFrame>,
        failures: &mut Failures,
    ) {
        if let Some(materials_path) = self.out_materials {
            let result = mixing::resolve_and_save_materials_csv(
                materials_path,
                bundle_materials,
                snapshot,
                materials_opts,
            );
            failures.finish("Materials CSV", materials_path, result);
        }
        if let Some(mixing_path) = self.out_mixing {
            let result = mixing::resolve_and_save_mixing_csv(
                mixing_path,
                mixing_ref,
                snapshot,
                materials_opts,
            );
            failures.finish("Mixing CSV", mixing_path, result);
        }
    }
}
