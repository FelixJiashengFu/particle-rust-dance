use super::{bootstrap::Bootstrap, Args, Input};
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, sha256_hex, validate_output_dir, write_manifest_json,
    DiagnosticsStatus, StudyArtifacts, StudyKind, StudyManifestV2, STUDY_SCHEMA_V2,
};
use anyhow::{ensure, Result};
use hive_analytics::umbrella::Profile;
use serde::Serialize;
use std::{fs, io::Read, path::Path};

const HTML: &str = include_str!("report.html");

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    version: &'static str,
    sha256: &'a str,
    source: Option<Source>,
    unit: &'a str,
    min: f64,
    max: f64,
    tolerance: f64,
    max_iterations: usize,
    sampling: &'a [super::Grid],
    #[serde(flatten)]
    profile: &'a Profile,
    bootstrap: Option<&'a Bootstrap>,
    warnings: &'a [&'static str],
}

// Bind the generated sidecar to the exact input. Avoid copying paths, free text
// or unrelated manifest contents into shareable reports.
#[derive(Serialize)]
struct Source {
    generator: String,
    model: Option<String>,
    metadata_sha256: String,
    temperature_k: f64,
}

fn source(args: &Args, input: &Input) -> Result<Option<Source>> {
    let mut path = args.input.as_os_str().to_owned();
    path.push(".json");
    let path = Path::new(&path);
    if !path.try_exists()? {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(1_048_577)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1_048_576, "sidecar exceeds 1 MiB");
    let meta: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(
        meta["csv_sha256"].as_str() == Some(&input.sha256),
        "sidecar digest mismatch"
    );
    ensure!(
        meta["cv_unit"].as_str() == Some(&args.unit),
        "sidecar CV unit mismatch"
    );
    if let Some(unit) = meta.get("kappa_unit") {
        ensure!(
            unit.as_str() == Some("kBT / cv_unit^2"),
            "sidecar stiffness must use kBT / cv_unit^2"
        );
    }
    let temperature_k = meta["temperature_k"].as_f64().unwrap_or_default();
    ensure!(
        temperature_k > 0.0 && temperature_k.is_finite(),
        "invalid sidecar temperature"
    );
    let generator = meta["source"].as_str().unwrap_or("external");
    ensure!(generator.len() <= 128, "invalid source name");
    Ok(Some(Source {
        generator: generator.into(),
        model: meta["model"]
            .as_str()
            .filter(|s| s.len() <= 128)
            .map(str::to_owned),
        metadata_sha256: sha256_hex(&bytes),
        temperature_k,
    }))
}

fn warnings(profile: &Profile, bootstrap: Option<&Bootstrap>) -> Vec<&'static str> {
    let mut notes = Vec::new();
    if super::bootstrap::fragile_peak(profile) {
        notes.push("weak_peak_support");
    }
    if profile
        .adjacent_overlap
        .iter()
        .any(|pair| pair.coefficient < 0.1)
    {
        notes.push("low_adjacent_overlap");
    }
    let mut occupied = profile.bins.iter().skip_while(|b| b.count == 0);
    if occupied.any(|b| b.count == 0) && occupied.any(|b| b.count > 0) {
        notes.push("internal_sampling_gap");
    }
    if profile
        .bins
        .iter()
        .any(|b| b.count > 0 && b.probability == 0.0)
    {
        notes.push("probability_underflow");
    }
    if let Some(bs) = bootstrap {
        if bs.solved_with_reference != bs.requested as usize {
            notes.push("incomplete_bootstrap");
        }
        if bs
            .intervals
            .iter()
            .zip(&profile.bins)
            .any(|(ci, b)| b.count > 0 && ci.lower_kbt.is_none())
        {
            notes.push("missing_intervals");
        }
    }
    notes
}

fn write_tables(stage: &Path, profile: &Profile, bootstrap: Option<&Bootstrap>) -> Result<()> {
    let mut out = csv::Writer::from_path(stage.join("profile.csv"))?;
    out.write_record([
        "center",
        "count",
        "contributing_windows",
        "probability",
        "free_energy_kbt",
        "bootstrap_valid",
        "lower_kbt",
        "upper_kbt",
    ])?;
    for (i, b) in profile.bins.iter().enumerate() {
        let ci = bootstrap.map(|bs| &bs.intervals[i]);
        out.serialize((
            b.center,
            b.count,
            b.contributing_windows,
            b.probability,
            b.free_energy_kbt,
            ci.map(|v| v.valid),
            ci.and_then(|v| v.lower_kbt),
            ci.and_then(|v| v.upper_kbt),
        ))?;
    }
    out.flush()?;
    let mut out = csv::Writer::from_path(stage.join("overlap.csv"))?;
    for pair in &profile.adjacent_overlap {
        out.serialize(pair)?;
    }
    out.flush()?;
    Ok(())
}

pub(super) fn write(
    args: &Args,
    input: &Input,
    profile: &Profile,
    bootstrap: Option<&Bootstrap>,
) -> Result<Vec<&'static str>> {
    let warnings = warnings(profile, bootstrap);
    let report = Report {
        schema: "particle-umbrella/1",
        version: env!("CARGO_PKG_VERSION"),
        sha256: &input.sha256,
        source: source(args, input)?,
        unit: &args.unit,
        min: args.min,
        max: args.max,
        tolerance: args.tolerance,
        max_iterations: args.max_iterations,
        sampling: &input.grids,
        profile,
        bootstrap,
        warnings: &warnings,
    };
    let out = &args.out;
    validate_output_dir(out, false)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let stage = tmp.path().join("analysis");
    fs::create_dir(&stage)?;
    write_tables(&stage, profile, bootstrap)?;
    let payload = serde_json::to_string(&report)?;
    let html =
        crate::report::render_html(HTML, &report, crate::report::UMBRELLA_TRANSLATIONS_JSON)?;
    fs::write(stage.join("index.html"), html)?;
    fs::write(stage.join("profile.json"), payload)?;
    let (units, length_unit, energy_unit) = match args.unit.as_str() {
        "nm" | "angstrom" => ("physical", Some(args.unit.clone()), Some("kBT".to_string())),
        _ => ("reduced", None, None),
    };
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Umbrella,
        name: "Particle/Dance · Umbrella WHAM".to_string(),
        preset: None,
        backend: "umbrella".to_string(),
        seeds: vec![args.seed],
        steps: 0,
        units: units.to_string(),
        length_unit,
        energy_unit,
        binary_version: env!("CARGO_PKG_VERSION").to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts: StudyArtifacts {
            profile_json: Some("profile.json".to_string()),
            profile_csv: Some("profile.csv".to_string()),
            overlap_csv: Some("overlap.csv".to_string()),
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
    seal(&stage)?;
    publish_staged_dir(&stage, out, false)?;
    Ok(warnings)
}

/// Studio adds the effective input and optional comparisons before the final seal.
pub(super) fn seal(stage: &Path) -> Result<()> {
    seal_bundle(
        stage,
        "Particle/Dance · Umbrella WHAM",
        "Harmonic umbrella WHAM free-energy profile (particle-umbrella/1).",
    )
}
