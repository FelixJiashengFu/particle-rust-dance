//! Persistent UI state, filtering, and sorting logic for the bundle sweep overview.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::studio::bundle::{BundleRunContext, SweepConditionMetric, SweepConditionSummaryRow};

const SWEEP_VIEW_STATE_ID: &str = "bundle_sweep_view_state";
pub(super) const SWEEP_TABLE_DEFAULT_HEIGHT: f32 = 200.0;
pub(super) const SWEEP_TABLE_EXPANDED_HEIGHT: f32 = 340.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SweepSortColumn {
    #[default]
    Condition,
    Mean,
    Rhat,
    MinNeff,
    Warnings,
}

impl SweepSortColumn {
    pub(super) fn default_ascending(self) -> bool {
        matches!(self, Self::Condition | Self::MinNeff)
    }
}

#[derive(Debug, Clone)]
pub(super) struct SweepViewState {
    pub selected_obs: String,
    pub x_axis: String,
    pub warnings_only: bool,
    pub axis_filters: BTreeMap<String, Option<f64>>,
    pub sort_col: SweepSortColumn,
    pub sort_asc: bool,
    pub table_height: f32,
}

impl Default for SweepViewState {
    fn default() -> Self {
        Self {
            selected_obs: String::new(),
            x_axis: String::new(),
            warnings_only: false,
            axis_filters: BTreeMap::new(),
            sort_col: SweepSortColumn::Condition,
            sort_asc: true,
            table_height: SWEEP_TABLE_DEFAULT_HEIGHT,
        }
    }
}

pub(super) fn default_observable(bundle: &BundleRunContext) -> String {
    bundle
        .diagnostics_column
        .as_deref()
        .filter(|col| bundle.sweep_observable_names.iter().any(|n| n == col))
        .or_else(|| bundle.sweep_observable_names.first().map(String::as_str))
        .unwrap_or("potential_energy")
        .to_string()
}

pub(super) fn approx_eq(a: f64, b: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= 1e-9 * scale
}

impl SweepViewState {
    pub(super) fn load(ctx: &egui::Context, bundle: &BundleRunContext) -> Self {
        let id = egui::Id::unique(SWEEP_VIEW_STATE_ID);
        let mut state: Self = ctx.data(|d| d.get_temp(id)).unwrap_or_default();
        state.reconcile(bundle);
        state
    }

    pub(super) fn store(&self, ctx: &egui::Context) {
        let id = egui::Id::unique(SWEEP_VIEW_STATE_ID);
        ctx.data_mut(|d| d.insert_temp(id, self.clone()));
    }

    pub(super) fn reconcile(&mut self, bundle: &BundleRunContext) {
        if self.selected_obs.is_empty()
            || (!bundle.sweep_observable_names.is_empty()
                && !bundle
                    .sweep_observable_names
                    .iter()
                    .any(|n| n == &self.selected_obs))
        {
            self.selected_obs = default_observable(bundle);
        }
        if self.x_axis.is_empty() || !bundle.parameter_axes.iter().any(|a| a.path == self.x_axis) {
            self.x_axis = bundle
                .parameter_axes
                .first()
                .map(|a| a.path.clone())
                .unwrap_or_default();
        }
        self.axis_filters
            .retain(|k, _| bundle.parameter_axes.iter().any(|a| a.path == *k));
        self.table_height = self.table_height.clamp(148.0, 480.0);
    }

    pub(super) fn toggle_sort(&mut self, col: SweepSortColumn) {
        if self.sort_col == col {
            self.sort_asc = !self.sort_asc;
        } else {
            self.sort_col = col;
            self.sort_asc = col.default_ascending();
        }
    }

    pub(super) fn filtered_row_indices(&self, bundle: &BundleRunContext) -> Vec<usize> {
        let default_metric = SweepConditionMetric::default();
        bundle
            .sweep_rows
            .iter()
            .enumerate()
            .filter(|(_, row)| {
                if self.warnings_only {
                    let metric = row
                        .metrics
                        .get(&self.selected_obs)
                        .unwrap_or(&default_metric);
                    if metric.warning_count == 0 {
                        return false;
                    }
                }
                for (axis_path, filter_val) in &self.axis_filters {
                    if let Some(target) = *filter_val {
                        match row.params.get(axis_path).copied() {
                            Some(actual) if approx_eq(actual, target) => {}
                            _ => return false,
                        }
                    }
                }
                true
            })
            .map(|(idx, _)| idx)
            .collect()
    }

    pub(super) fn sort_row_indices(&self, bundle: &BundleRunContext, indices: &mut [usize]) {
        let obs = &self.selected_obs;
        let col = self.sort_col;
        let asc = self.sort_asc;
        indices.sort_by(|&a_idx, &b_idx| {
            let a = &bundle.sweep_rows[a_idx];
            let b = &bundle.sweep_rows[b_idx];
            compare_rows(a, b, obs, col, asc)
        });
    }
}

/// Reads the currently selected sweep observable from `egui::Context` temp data for CSV export.
pub(crate) fn read_active_sweep_observable(
    ctx: &egui::Context,
    bundle: &BundleRunContext,
) -> String {
    SweepViewState::load(ctx, bundle).selected_obs
}

fn cmp_opt_f64(a: Option<f64>, b: Option<f64>, asc: bool) -> Ordering {
    let a = a.filter(|v| v.is_finite());
    let b = b.filter(|v| v.is_finite());
    match (a, b) {
        (Some(va), Some(vb)) => {
            let ord = va.total_cmp(&vb);
            if asc {
                ord
            } else {
                ord.reverse()
            }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn compare_rows(
    a: &SweepConditionSummaryRow,
    b: &SweepConditionSummaryRow,
    obs: &str,
    col: SweepSortColumn,
    asc: bool,
) -> Ordering {
    let default_metric = SweepConditionMetric::default();
    let ma = a.metrics.get(obs).unwrap_or(&default_metric);
    let mb = b.metrics.get(obs).unwrap_or(&default_metric);
    let primary = match col {
        SweepSortColumn::Condition => {
            let ord = a.condition_index.cmp(&b.condition_index);
            if asc {
                ord
            } else {
                ord.reverse()
            }
        }
        SweepSortColumn::Mean => cmp_opt_f64(ma.mean, mb.mean, asc),
        SweepSortColumn::Rhat => cmp_opt_f64(ma.rhat, mb.rhat, asc),
        SweepSortColumn::MinNeff => cmp_opt_f64(ma.min_n_eff, mb.min_n_eff, asc),
        SweepSortColumn::Warnings => {
            let ord = ma.warning_count.cmp(&mb.warning_count);
            if asc {
                ord
            } else {
                ord.reverse()
            }
        }
    };
    primary.then_with(|| a.condition_index.cmp(&b.condition_index))
}
