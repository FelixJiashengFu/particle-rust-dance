//! UTF-8 CSV export for multi-condition sweep summary tables.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

use super::{BundleRunContext, SweepConditionMetric, SweepConditionSummaryRow};

/// Frozen sweep summary snapshot staged while the native save dialog is open,
/// then written to disk off the UI thread by `ExportWorker`.
#[derive(Debug, Clone)]
pub struct SweepSummaryExportSnapshot {
    pub observable: String,
    pub param_columns: Vec<String>,
    pub rows: Vec<SweepConditionSummaryRow>,
}

impl SweepSummaryExportSnapshot {
    /// Captures the sweep rows, parameter columns, and active observable from `bundle`.
    pub fn from_bundle(bundle: &BundleRunContext, active_observable: Option<&str>) -> Option<Self> {
        if bundle.sweep_rows.is_empty() {
            return None;
        }
        let observable = active_observable
            .filter(|name| bundle.sweep_observable_names.iter().any(|n| n == name))
            .or_else(|| {
                bundle
                    .diagnostics_column
                    .as_deref()
                    .filter(|col| bundle.sweep_observable_names.iter().any(|n| n == col))
            })
            .or_else(|| bundle.sweep_observable_names.first().map(String::as_str))
            .unwrap_or("potential_energy")
            .to_string();

        let mut seen = BTreeSet::new();
        let mut param_columns = Vec::new();
        for axis in &bundle.parameter_axes {
            if seen.insert(axis.path.clone()) {
                param_columns.push(axis.path.clone());
            }
        }
        for row in &bundle.sweep_rows {
            for key in row.params.keys() {
                if seen.insert(key.clone()) {
                    param_columns.push(key.clone());
                }
            }
        }

        Some(Self {
            observable,
            param_columns,
            rows: bundle.sweep_rows.clone(),
        })
    }
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn fmt_opt_f64(value: Option<f64>) -> String {
    match value.filter(|v| v.is_finite()) {
        Some(v) => format!("{v}"),
        None => String::new(),
    }
}

/// Writes a UTF-8 CSV containing condition indices, parameter values, `mean`, `sem`, `rhat`,
/// `min_n_eff`, and `warning_count` for the active observable.
pub fn write_sweep_summary_csv(path: &Path, snapshot: &SweepSummaryExportSnapshot) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("Cannot create sweep summary CSV `{}`", path.display()))?;
    let mut writer = BufWriter::new(file);

    let mut header = Vec::with_capacity(snapshot.param_columns.len() + 7);
    header.push("condition_index".to_string());
    for col in &snapshot.param_columns {
        header.push(csv_escape(col));
    }
    header.extend([
        "observable".to_string(),
        "mean".to_string(),
        "sem".to_string(),
        "rhat".to_string(),
        "min_n_eff".to_string(),
        "warning_count".to_string(),
    ]);
    writeln!(writer, "{}", header.join(","))?;

    let obs_escaped = csv_escape(&snapshot.observable);
    let default_metric = SweepConditionMetric::default();
    for row in &snapshot.rows {
        let metric = row
            .metrics
            .get(&snapshot.observable)
            .unwrap_or(&default_metric);
        let mut fields = Vec::with_capacity(snapshot.param_columns.len() + 7);
        fields.push(row.condition_index.to_string());
        for col in &snapshot.param_columns {
            fields.push(fmt_opt_f64(row.params.get(col).copied()));
        }
        fields.push(obs_escaped.clone());
        fields.push(fmt_opt_f64(metric.mean));
        fields.push(fmt_opt_f64(metric.sem));
        fields.push(fmt_opt_f64(metric.rhat));
        fields.push(fmt_opt_f64(metric.min_n_eff));
        fields.push(metric.warning_count.to_string());
        writeln!(writer, "{}", fields.join(","))?;
    }

    writer.flush()?;
    Ok(())
}
