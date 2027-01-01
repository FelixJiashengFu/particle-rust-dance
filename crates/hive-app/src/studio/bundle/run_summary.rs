//! Bounded parsing and hydration of per-run `SummaryReport` JSON files referenced
//! by `ConditionRef.run_files` inside a `hive-study/2` bundle.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use hive_analytics::sweep::MAX_STUDY_JSON_BYTES;
use hive_analytics::{
    DensityProfile, Ensemble, MaterialMorphology, MsdPoint, RdfResult, StructureFactor,
    ThermoHistory, ThermoPoint, ThermoSummary, VelocityHistogram,
};
use serde::Deserialize;

use super::io::read_text_bounded;

/// Snapshot of final thermodynamic observables stored in a run summary JSON.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct SavedThermoSnapshot {
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub total_energy: f32,
    pub temperature: f32,
    pub msqv: f32,
    pub pressure: f32,
    pub samples_recorded: usize,
}

/// Typed fallback summary hydrated from a `run_files` JSON when embedded `curves` are absent.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedRunSummary {
    pub particle_count: usize,
    pub equilibration_discard: Option<f64>,
    pub ensemble: Option<Ensemble>,
    pub canonical_fluctuations: Option<bool>,
    pub thermodynamics: Option<SavedThermoSnapshot>,
    pub thermo_summary: Option<ThermoSummary>,
}

/// Optional curve series hydrated from `SummaryReport.curves` when present in a `run_files` JSON.
#[derive(Debug, Clone, Default)]
pub struct HydratedRunCurves {
    pub is_3d: Option<bool>,
    pub particle_count: usize,
    pub velocity_hist: Option<VelocityHistogram>,
    pub rdf: Option<RdfResult>,
    pub structure: Option<StructureFactor>,
    pub pair_structure: BTreeMap<String, StructureFactor>,
    pub msd: Vec<MsdPoint>,
    pub msd_origin_time: Option<f64>,
    pub order_history: Vec<[f64; 2]>,
    pub density: Option<DensityProfile>,
    pub materials: Option<MaterialMorphology>,
}

impl HydratedRunCurves {
    fn has_any(&self) -> bool {
        self.velocity_hist.is_some()
            || self.rdf.is_some()
            || self.structure.is_some()
            || !self.pair_structure.is_empty()
            || !self.msd.is_empty()
            || !self.order_history.is_empty()
            || self.density.is_some()
            || self.materials.is_some()
    }
}

/// Result of parsing a per-run `SummaryReport` JSON file off the UI thread.
pub(super) struct ParsedRunSummary {
    pub thermo_history: ThermoHistory,
    pub used_saved_thermo: bool,
    pub curves: Option<Box<HydratedRunCurves>>,
    pub saved_summary: Option<SavedRunSummary>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawSummaryStatistics {
    equilibration_discard: Option<f64>,
    ensemble: Option<Ensemble>,
    canonical_fluctuations: Option<bool>,
    thermo: Option<ThermoSummary>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawSummaryCurves {
    thermodynamics: Vec<ThermoPoint>,
    velocity_histogram: Option<VelocityHistogram>,
    rdf: Option<RdfResult>,
    structure_factor: Option<StructureFactor>,
    pair_structure_factors: Option<BTreeMap<String, StructureFactor>>,
    msd: Vec<MsdPoint>,
    msd_origin_time: Option<f64>,
    order_history: Vec<[f64; 2]>,
    density_profile: Option<DensityProfile>,
    materials: Option<MaterialMorphology>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawSummaryReport {
    is_3d: Option<bool>,
    particle_count: usize,
    thermodynamics: Option<SavedThermoSnapshot>,
    statistics: Option<RawSummaryStatistics>,
    curves: Option<RawSummaryCurves>,
}

/// Parses a `SummaryReport` JSON file with bounded reads, hydrating `ThermoHistory` and optional
/// curve fields when `curves` is present or attaching a typed `SavedRunSummary` fallback.
pub(super) fn parse_run_summary_bounded(
    path: &Path,
    thermo_capacity: usize,
) -> Result<ParsedRunSummary> {
    let text = read_text_bounded(path, MAX_STUDY_JSON_BYTES as u64, "run summary JSON")?;
    let raw: RawSummaryReport = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in `{}`", path.display()))?;

    let mut thermo_history = ThermoHistory::new(thermo_capacity.max(1));
    let mut used_saved_thermo = false;
    let mut curves_out = None;

    if let Some(raw_curves) = raw.curves {
        if !raw_curves.thermodynamics.is_empty() {
            for pt in raw_curves.thermodynamics {
                thermo_history.push(pt);
            }
            used_saved_thermo = !thermo_history.is_empty();
        }
        let hydrated = HydratedRunCurves {
            is_3d: raw.is_3d,
            particle_count: raw.particle_count,
            velocity_hist: raw_curves.velocity_histogram,
            rdf: raw_curves.rdf,
            structure: raw_curves.structure_factor,
            pair_structure: raw_curves.pair_structure_factors.unwrap_or_default(),
            msd: raw_curves.msd,
            msd_origin_time: raw_curves.msd_origin_time,
            order_history: raw_curves.order_history,
            density: raw_curves.density_profile,
            materials: raw_curves.materials,
        };
        if hydrated.has_any() || raw.particle_count > 0 {
            curves_out = Some(Box::new(hydrated));
        }
    }

    let stats = raw.statistics;
    let thermo_summary = stats.as_ref().and_then(|s| s.thermo.clone());
    let saved_summary = if raw.thermodynamics.is_some() || thermo_summary.is_some() {
        Some(SavedRunSummary {
            particle_count: raw.particle_count,
            equilibration_discard: stats.as_ref().and_then(|s| s.equilibration_discard),
            ensemble: stats.as_ref().and_then(|s| s.ensemble),
            canonical_fluctuations: stats.as_ref().and_then(|s| s.canonical_fluctuations),
            thermodynamics: raw.thermodynamics,
            thermo_summary,
        })
    } else {
        None
    };

    Ok(ParsedRunSummary {
        thermo_history,
        used_saved_thermo,
        curves: curves_out,
        saved_summary,
    })
}

/// Loads `ThermoHistory` and optional `run_files` summary/curves for an analytics-only run.
pub(super) fn load_analytics_only_sources(
    bundle_root: &Path,
    cond_index: usize,
    run_opt: &super::BundleRunOption,
    thermo_capacity: usize,
) -> Result<ParsedRunSummary, String> {
    if let Some(rel) = run_opt.thermo_file.as_deref() {
        let thermo_path =
            super::resolve_bundle_relative_path(bundle_root, rel).map_err(|e| format!("{e:#}"))?;
        let thermo_history = super::parse_thermo_csv_bounded(&thermo_path, thermo_capacity)
            .map_err(|e| format!("{e:#}"))?;
        return Ok(ParsedRunSummary {
            thermo_history,
            used_saved_thermo: true,
            curves: None,
            saved_summary: None,
        });
    }
    if let Some(rel) = run_opt.run_file.as_deref() {
        let run_path =
            super::resolve_bundle_relative_path(bundle_root, rel).map_err(|e| format!("{e:#}"))?;
        return parse_run_summary_bounded(&run_path, thermo_capacity).map_err(|e| format!("{e:#}"));
    }
    Err(format!(
        "Run {} in condition {} has no trajectory, thermo CSV, or run summary file",
        run_opt.run_index, cond_index
    ))
}
