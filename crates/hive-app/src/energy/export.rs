use super::Mode;
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, validate_output_dir, write_manifest_json, DiagnosticsStatus,
    StudyArtifacts, StudyKind, StudyManifestV2, STUDY_SCHEMA_V2,
};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const TEMPLATE: &str = include_str!("../../../../tools/energy_lab/report.html");

fn cell(value: &Value) -> String {
    let text = match value {
        Value::Null => return String::new(),
        Value::Array(v) => v
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" | "),
        Value::String(s) => s.to_owned(),
        _ => return value.to_string(),
    };
    if text.trim_start().starts_with(['=', '+', '-', '@']) {
        format!("'{text}")
    } else {
        text
    }
}

fn write_table(path: &Path, records: &[Value]) -> Result<()> {
    let columns: BTreeSet<_> = records
        .iter()
        .filter_map(Value::as_object)
        .flat_map(|row| row.keys().map(String::as_str))
        .filter(|k| *k != "series")
        .collect();
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    {
        let mut csv = csv::Writer::from_writer(&mut bytes);
        csv.write_record(&columns)?;
        for row in records {
            csv.write_record(columns.iter().map(|key| cell(&row[*key])))?;
        }
        csv.flush()?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn tables(stage: &Path, mode: Mode, data: &Value) -> Result<()> {
    let rows = data[mode.table()].as_array().context("Missing results")?;
    write_table(&stage.join("summary.csv"), rows)?;
    let path = stage.join("conditions.csv");
    if mode == Mode::Transport {
        let mut record = json!({});
        for key in [
            "dimensions",
            "cell_measure",
            "kbt",
            "charged_particles",
            "start",
            "stop",
            "haven_ratio",
        ] {
            record[key] = data[key].clone();
        }
        write_table(&path, &[record])
    } else {
        write_table(
            &path,
            data["conditions"].as_array().context("Missing groups")?,
        )
    }
}

pub(super) fn write(out: &Path, mode: Mode, data: &Value, lang: super::UiLang) -> Result<()> {
    validate_output_dir(out, false)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let stage = tmp.path().join("study");
    fs::create_dir(&stage)?;
    tables(&stage, mode, data)?;
    let mut fields: BTreeMap<_, _> = data
        .as_object()
        .context("Invalid report")?
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let locale = json!(if lang == super::UiLang::Zh {
        "zh"
    } else {
        "en"
    });
    fields.insert("lang", &locale);
    let payload = serde_json::to_string(&fields)?;
    let html = TEMPLATE.replace("__ENERGY_DATA__", &payload.replace('<', "\\u003c"));
    fs::write(stage.join("results.json"), payload)?;
    fs::write(stage.join("index.html"), html)?;
    let (units, energy_unit) = match mode {
        Mode::Transport => ("reduced", None),
        Mode::Her => ("physical", Some("eV".to_string())),
        Mode::Hydrogen | Mode::Battery => ("physical", None),
    };
    let name = format!("Particle/Dance · Energy ({})", mode.id());
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Energy,
        name: name.clone(),
        preset: Some(mode.id().to_string()),
        backend: "energy".to_string(),
        seeds: vec![0],
        steps: 0,
        units: units.to_string(),
        length_unit: None,
        energy_unit,
        binary_version: env!("CARGO_PKG_VERSION").to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts: StudyArtifacts {
            results_json: Some("results.json".to_string()),
            summary_csv: Some("summary.csv".to_string()),
            conditions_csv: Some("conditions.csv".to_string()),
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
        &name,
        "Offline electrochemistry and transport analysis (particle-energy/1).",
    )?;
    publish_staged_dir(&stage, out, false)?;
    Ok(())
}

pub(super) fn export_new(
    parent: &Path,
    mode: Mode,
    data: &Value,
    lang: super::UiLang,
) -> Result<PathBuf> {
    for i in 1..=10000 {
        let suffix = if i == 1 {
            String::new()
        } else {
            format!("-{i}")
        };
        let path = parent.join(format!("energy-{}{suffix}", mode.id()));
        if path.symlink_metadata().is_err() {
            write(&path, mode, data, lang)?;
            return Ok(path);
        }
    }
    anyhow::bail!("Please choose another folder")
}

#[cfg(test)]
mod tests {
    use super::TEMPLATE;

    #[test]
    fn report_template_preserves_wcag_a11y_and_offline_contract() {
        assert!(TEMPLATE.contains("default-src 'none'"));
        assert!(TEMPLATE.contains("__ENERGY_DATA__"));
        assert!(TEMPLATE.contains("border:1px solid #6a8289"));
        assert!(TEMPLATE.contains("border-color:#7fa1ab"));
        assert!(TEMPLATE.contains(":focus-visible"));
        assert!(TEMPLATE.contains("#237ac4"));
        assert!(TEMPLATE.contains("#ffd37d"));
        let main_end = TEMPLATE.find("</main>").expect("</main> closing tag");
        let footer_start = TEMPLATE
            .find("<footer id=\"foot\">")
            .expect("footer landmark");
        assert!(
            footer_start > main_end,
            "<footer id=\"foot\"> must sit outside </main>"
        );
        assert!(TEMPLATE.contains("setAttribute(\"scope\",\"col\")"));
        assert!(TEMPLATE.contains("setAttribute(\"aria-labelledby\",titleId)"));
        assert!(TEMPLATE.contains("<label id=\"conditionLabel\" for=\"condition\">"));
        assert!(TEMPLATE.contains("<label id=\"metricLabel\" for=\"metric\">"));
        assert!(TEMPLATE.contains("setAttribute(\"role\",\"status\")"));
        assert!(TEMPLATE.contains("setAttribute(\"aria-live\",\"polite\")"));
        assert!(TEMPLATE.contains("tabindex:\"0\""));
        assert!(TEMPLATE.contains("chart.onkeydown="));
        assert!(TEMPLATE.contains("langBtn.lang=zh?\"en\":\"zh-CN\""));
    }
}
