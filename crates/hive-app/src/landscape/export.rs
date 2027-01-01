use super::{Regions, Selection, Study};
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, sha256_hex, validate_output_dir, write_manifest_json,
    DiagnosticsStatus, StudyArtifacts, StudyKind, StudyManifestV2, STUDY_SCHEMA_V2,
};
use anyhow::{ensure, Result};
use hive_analytics::landscape::{Cell, Surface};
use serde::Serialize;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

const MAX_SERIALIZED_HALF_CELLS: usize = 16_384;

#[derive(Serialize)]
struct SurfaceExport<'a> {
    x: hive_analytics::landscape::Axis,
    y: hive_analytics::landscape::Axis,
    cells: &'a [Cell],
    marginal_x: &'a [Cell],
    marginal_y: &'a [Cell],
    count: usize,
    positive_count: usize,
    kish_ess: f64,
    split_tv: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    half1_probability: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    half2_probability: Option<&'a [f64]>,
    occupied_cells: usize,
    components: usize,
    low_ess_mass: f64,
    max_weight_fraction: f64,
}

impl<'a> SurfaceExport<'a> {
    fn from_surface(s: &'a Surface) -> Self {
        let include_halves = s.cells.len() <= MAX_SERIALIZED_HALF_CELLS;
        Self {
            x: s.x,
            y: s.y,
            cells: &s.cells,
            marginal_x: &s.marginal_x,
            marginal_y: &s.marginal_y,
            count: s.count,
            positive_count: s.positive_count,
            kish_ess: s.kish_ess,
            split_tv: s.split_tv,
            half1_probability: include_halves
                .then_some(s.half1_probability.as_deref())
                .flatten(),
            half2_probability: include_halves
                .then_some(s.half2_probability.as_deref())
                .flatten(),
            occupied_cells: s.occupied_cells,
            components: s.components,
            low_ess_mass: s.low_ess_mass,
            max_weight_fraction: s.max_weight_fraction,
        }
    }
}

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    version: &'static str,
    sha256: &'a str,
    metadata_sha256: Option<String>,
    metadata: &'a Value,
    selection: &'a Selection,
    surface: SurfaceExport<'a>,
    regions: &'a Option<Regions>,
    warnings: Vec<&'static str>,
}

fn warnings(study: &Study) -> Vec<&'static str> {
    let mut out = Vec::new();
    let s = &study.surface;
    if s.components > 1 {
        out.push("disconnected_support");
    }
    if s.low_ess_mass > 0.05 {
        out.push("sparse_mass");
    }
    if s.split_tv.is_none_or(|t| t > 0.2) {
        out.push("split_disagreement");
    }
    if s.max_weight_fraction > 0.1 {
        out.push("dominant_weight");
    }
    if let Some(r) = &study.regions {
        if r.comparison.delta_f_kbt.is_none() {
            out.push("empty_region");
        }
        if r.comparison
            .interval
            .is_some_and(|ci| ci.lower_kbt.is_none())
        {
            out.push("insufficient_blocks");
        }
    }
    out
}

fn report(study: &Study) -> Report<'_> {
    Report {
        schema: "particle-landscape/1",
        version: env!("CARGO_PKG_VERSION"),
        sha256: &study.data.sha256,
        metadata_sha256: study.data.sidecar.as_deref().map(sha256_hex),
        metadata: &study.data.metadata,
        selection: &study.selection,
        surface: SurfaceExport::from_surface(&study.surface),
        regions: &study.regions,
        warnings: warnings(study),
    }
}

pub(super) fn json(study: &Study) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&report(study))?)
}

fn tables(dir: &Path, study: &Study) -> Result<()> {
    let s = &study.surface;
    let mut writer = csv::Writer::from_path(dir.join("cells.csv"))?;
    writer.write_record([
        "ix",
        "iy",
        "x_center",
        "y_center",
        "count",
        "probability",
        "free_energy_kbt",
        "kish_ess",
        "region",
    ])?;
    for (k, cell) in s.cells.iter().enumerate() {
        let (i, j) = (k % s.x.bins, k / s.x.bins);
        let region = study.regions.as_ref().map_or("", |r| {
            if r.a.contains(i, j) {
                "A"
            } else if r.b.contains(i, j) {
                "B"
            } else {
                ""
            }
        });
        writer.serialize((
            i,
            j,
            s.x.center(i),
            s.y.center(j),
            cell.count,
            cell.probability,
            cell.free_energy_kbt,
            cell.kish_ess,
            region,
        ))?;
    }
    writer.flush()?;
    let mut writer = csv::Writer::from_path(dir.join("marginals.csv"))?;
    writer.write_record([
        "axis",
        "index",
        "center",
        "count",
        "probability",
        "free_energy_kbt",
        "kish_ess",
    ])?;
    for (key, axis, values) in [("x", s.x, &s.marginal_x), ("y", s.y, &s.marginal_y)] {
        for (
            i,
            Cell {
                count,
                probability,
                free_energy_kbt,
                kish_ess,
            },
        ) in values.iter().enumerate()
        {
            writer.serialize((
                key,
                i,
                axis.center(i),
                count,
                probability,
                free_energy_kbt,
                kish_ess,
            ))?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn write(study: &Study, out: &Path, check: Option<&Value>) -> Result<()> {
    validate_output_dir(out, false)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let stage = temp.path().join("results");
    fs::create_dir(&stage)?;
    let report_doc = report(study);
    let payload = serde_json::to_vec(&report_doc)?;
    let html = crate::report::render_html(
        include_str!("report.html"),
        &report_doc,
        crate::report::LANDSCAPE_TRANSLATIONS_JSON,
    )?;
    fs::write(stage.join("index.html"), html)?;
    fs::write(stage.join("landscape.json"), &payload)?;
    fs::write(stage.join("paired.csv"), &study.data.raw)?;
    if let Some(meta) = &study.data.sidecar {
        fs::write(stage.join("paired.csv.json"), meta)?;
    }
    if let Some(doc) = check {
        ensure!(
            doc["profile_sha256"] == sha256_hex(&payload),
            "Benchmark no longer matches this grid"
        );
        fs::write(
            stage.join("benchmark.json"),
            serde_json::to_vec_pretty(doc)?,
        )?;
    }
    tables(&stage, study)?;
    let preset = study
        .data
        .metadata
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(str::to_string);
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Landscape,
        name: "Particle/Dance · Free-Energy Landscape".to_string(),
        preset,
        backend: "landscape".to_string(),
        seeds: vec![0],
        steps: 0,
        units: "reduced".to_string(),
        length_unit: None,
        energy_unit: None,
        binary_version: env!("CARGO_PKG_VERSION").to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts: StudyArtifacts {
            landscape_json: Some("landscape.json".to_string()),
            paired_csv: Some("paired.csv".to_string()),
            cells_csv: Some("cells.csv".to_string()),
            marginals_csv: Some("marginals.csv".to_string()),
            paired_metadata_json: study
                .data
                .sidecar
                .as_ref()
                .map(|_| "paired.csv.json".to_string()),
            benchmark_json: check.map(|_| "benchmark.json".to_string()),
            report_html: Some("index.html".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
        failed_runs: Vec::new(),
        execution: None,
    };
    write_manifest_json(&stage, &manifest)?;
    seal_bundle(
        &stage,
        "Particle/Dance · Free-Energy Landscape",
        "2D equilibrium probability and free-energy landscape (particle-landscape/1).",
    )?;
    publish_staged_dir(&stage, out, false)?;
    Ok(())
}

pub(super) fn save_new(study: &Study, parent: &Path, check: Option<&Value>) -> Result<PathBuf> {
    for i in 1..=10000 {
        let path = parent.join(format!("landscape-{i:03}"));
        if path.symlink_metadata().is_err() {
            write(study, &path, check)?;
            return Ok(path.join("index.html"));
        }
    }
    anyhow::bail!("Please choose another output directory")
}
