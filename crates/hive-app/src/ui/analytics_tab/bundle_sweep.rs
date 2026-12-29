//! Overview of a sweep in the Analytics tab: parameter axes, failed conditions,
//! interactive `mean ± SEM` response plot, triage filters, sortable table, and CSV export.

use std::collections::BTreeSet;

use egui::{ComboBox, RichText, ScrollArea, Ui, Vec2};

use crate::studio::bundle::{BundleRunContext, SweepConditionMetric, SweepConditionSummaryRow};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{amber, labeled_compact_button_enabled, text_muted, text_secondary};

use super::bundle_panel::{
    format_param, format_params_compact, render_metric_cell, show_long_list, NEFF_WARN_THRESHOLD,
    RHAT_WARN_THRESHOLD,
};
use super::bundle_sweep_plot::show_sweep_response_plot;
use super::bundle_sweep_state::{
    approx_eq, SweepSortColumn, SweepViewState, SWEEP_TABLE_DEFAULT_HEIGHT,
    SWEEP_TABLE_EXPANDED_HEIGHT,
};
use super::{csv_export_label, AnalyticsAction};

/// Shows the axes, failed conditions, triage controls, response plot, and sortable table.
pub(super) fn show_sweep_overview(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    action: &mut AnalyticsAction,
) {
    show_parameter_axes(ui, bundle);
    show_failed_conditions(ui, lang, bundle);

    let mut state = SweepViewState::load(ui.ctx(), bundle);
    show_sweep_toolbar(ui, lang, bundle, &mut state, action);
    show_sweep_filters(ui, lang, bundle, &mut state);

    let mut row_indices = state.filtered_row_indices(bundle);
    show_sweep_response_plot(ui, lang, bundle, &state, &row_indices, action);

    state.sort_row_indices(bundle, &mut row_indices);
    show_sweep_summary_table(ui, lang, bundle, &mut state, &row_indices, action);
    state.store(ui.ctx());
}

/// Lists the values of an axis, or the first ones, the last one and their number if there are many.
fn format_axis_values(values: &[f64]) -> String {
    const SHOWN: usize = 12;
    let join = |part: &[f64]| {
        let texts: Vec<_> = part.iter().map(|&v| format_param(v)).collect();
        texts.join(", ")
    };
    match values {
        [first @ .., last] if values.len() > SHOWN => format!(
            "[{}, …, {}] ({})",
            join(&first[..SHOWN - 1]),
            format_param(*last),
            values.len()
        ),
        _ => format!("[{}]", join(values)),
    }
}

fn format_compact_val(v: f64) -> String {
    if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-3) {
        format!("{v:.2e}")
    } else {
        format!("{v:.3}")
    }
}

fn format_mean_sem(mean: Option<f64>, sem: Option<f64>) -> String {
    match (mean, sem) {
        (Some(m), Some(s)) if m.is_finite() && s.is_finite() => {
            format!("{} ± {}", format_compact_val(m), format_compact_val(s))
        }
        (Some(m), _) if m.is_finite() => format_compact_val(m),
        _ => "—".to_string(),
    }
}

fn show_parameter_axes(ui: &mut Ui, bundle: &BundleRunContext) {
    if bundle.parameter_axes.is_empty() {
        return;
    }
    let summary = bundle
        .parameter_axes
        .iter()
        .map(|axis| {
            let short = axis.path.rsplit('.').next().unwrap_or(&axis.path);
            format!("{short}: {}", format_axis_values(&axis.values))
        })
        .collect::<Vec<_>>()
        .join(" · ");
    ui.label(RichText::new(summary).size(10.0).color(text_secondary()));
}

/// Explains the gaps in the condition numbers of a sweep with failed runs.
fn show_failed_conditions(ui: &mut Ui, lang: UiLang, bundle: &BundleRunContext) {
    const SHOWN: usize = 12;
    let failed: BTreeSet<usize> = bundle
        .sweep_summary
        .iter()
        .flat_map(|summary| &summary.failed_runs)
        .map(|run| run.condition_index)
        .collect();
    if failed.is_empty() {
        return;
    }
    let mut list: Vec<_> = failed.iter().take(SHOWN).map(|i| format!("#{i}")).collect();
    if failed.len() > SHOWN {
        list.push(format!("… ({})", failed.len()));
    }
    let title = lang.tr(Msg::BundleFailedConditions);
    let text = format!("⚠ {title}: {}", list.join(", "));
    ui.label(RichText::new(text).size(10.5).color(amber()));
}

fn show_sweep_toolbar(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    state: &mut SweepViewState,
    action: &mut AnalyticsAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::BundleSweepSummary))
                .size(10.5)
                .strong()
                .color(text_muted()),
        );
        if !bundle.sweep_observable_names.is_empty() {
            ui.label(
                RichText::new(format!("{}:", lang.tr(Msg::BundleObservable)))
                    .size(10.0)
                    .color(text_muted()),
            );
            ComboBox::from_id_salt("bundle_sweep_observable_selector")
                .selected_text(RichText::new(&state.selected_obs).size(10.5))
                .width(104.0)
                .show_ui(ui, |ui| {
                    for name in &bundle.sweep_observable_names {
                        ui.selectable_value(&mut state.selected_obs, name.clone(), name);
                    }
                });
        }
        let csv_label = csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::BundleSweepSummary));
        if labeled_compact_button_enabled(
            ui,
            !bundle.sweep_rows.is_empty(),
            RichText::new(lang.tr(Msg::SaveCsv)).size(10.5),
            &csv_label,
            Vec2::splat(22.0),
        )
        .clicked()
        {
            *action = AnalyticsAction::SaveSweepSummaryCsv;
        }
    });
}

fn show_sweep_filters(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    state: &mut SweepViewState,
) {
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(
            &mut state.warnings_only,
            RichText::new(lang.tr(Msg::BundleWarningsOnly)).size(10.5),
        );

        if bundle.parameter_axes.len() > 1 {
            ui.label(
                RichText::new(format!("{}:", lang.tr(Msg::BundleXAxis)))
                    .size(10.0)
                    .color(text_muted()),
            );
            let x_short = state
                .x_axis
                .rsplit('.')
                .next()
                .unwrap_or(&state.x_axis)
                .to_string();
            ComboBox::from_id_salt("bundle_sweep_x_axis_selector")
                .selected_text(RichText::new(x_short).size(10.5))
                .width(96.0)
                .show_ui(ui, |ui| {
                    for axis in &bundle.parameter_axes {
                        let short = axis.path.rsplit('.').next().unwrap_or(&axis.path);
                        ui.selectable_value(&mut state.x_axis, axis.path.clone(), short);
                    }
                });
        }

        let all_label = lang.tr(Msg::All);
        for axis in &bundle.parameter_axes {
            let short = axis.path.rsplit('.').next().unwrap_or(&axis.path);
            let current = state.axis_filters.get(&axis.path).copied().flatten();
            let current_text = current
                .map(format_param)
                .unwrap_or_else(|| all_label.to_string());
            ui.label(
                RichText::new(format!("{short}:"))
                    .size(10.0)
                    .color(text_muted()),
            );
            ComboBox::from_id_salt(("bundle_sweep_axis_filter", axis.path.as_str()))
                .selected_text(RichText::new(current_text).size(10.5))
                .width(72.0)
                .show_ui(ui, |ui| {
                    let mut next = current;
                    show_long_list(ui, axis.values.len() + 1, |ui, idx| {
                        if idx == 0 {
                            if ui.selectable_label(next.is_none(), all_label).clicked() {
                                next = None;
                            }
                        } else {
                            let val = axis.values[idx - 1];
                            let selected = next.is_some_and(|v| approx_eq(v, val));
                            if ui.selectable_label(selected, format_param(val)).clicked() {
                                next = Some(val);
                            }
                        }
                    });
                    if next != current {
                        state.axis_filters.insert(axis.path.clone(), next);
                    }
                });
        }

        let expanded = state.table_height > SWEEP_TABLE_DEFAULT_HEIGHT + 1.0;
        let toggle_msg = if expanded {
            Msg::BundleTableCompact
        } else {
            Msg::BundleTableExpand
        };
        let toggle_text = lang.tr(toggle_msg);
        if ui
            .small_button(RichText::new(toggle_text).size(10.0))
            .clicked()
        {
            state.table_height = if expanded {
                SWEEP_TABLE_DEFAULT_HEIGHT
            } else {
                SWEEP_TABLE_EXPANDED_HEIGHT
            };
        }
    });
}

fn render_sweep_row(
    ui: &mut Ui,
    bundle: &BundleRunContext,
    row: &SweepConditionSummaryRow,
    selected_obs: &str,
    action: &mut AnalyticsAction,
) {
    let is_active = row.condition_index == bundle.condition_index;
    let row_text = if row.params.is_empty() {
        format!("#{}", row.condition_index)
    } else {
        format!(
            "#{} {}",
            row.condition_index,
            format_params_compact(&row.params)
        )
    };
    if ui
        .selectable_label(is_active, RichText::new(row_text).size(10.5))
        .clicked()
        && !is_active
    {
        let next_run = bundle
            .conditions
            .iter()
            .find(|c| c.condition_index == row.condition_index)
            .and_then(|c| {
                c.runs
                    .iter()
                    .find(|r| r.run_index == bundle.run_index)
                    .or_else(|| c.runs.first())
            })
            .map_or(0, |r| r.run_index);
        *action = AnalyticsAction::SelectBundleRun {
            condition_index: row.condition_index,
            run_index: next_run,
        };
    }

    let metric = row
        .metrics
        .get(selected_obs)
        .cloned()
        .unwrap_or_else(SweepConditionMetric::default);
    ui.label(RichText::new(format_mean_sem(metric.mean, metric.sem)).size(10.5));
    render_metric_cell(ui, metric.rhat, 3, |v| v > RHAT_WARN_THRESHOLD);
    render_metric_cell(ui, metric.min_n_eff, 1, |v| v < NEFF_WARN_THRESHOLD);
    if metric.warning_count > 0 {
        let resp = ui.label(
            RichText::new(format!("⚠ {}", metric.warning_count))
                .size(10.5)
                .color(amber()),
        );
        if let Some(cd) = bundle.condition_diagnostics.get(&row.condition_index) {
            let mut tip: BTreeSet<&str> = cd
                .runs
                .iter()
                .flat_map(|r| r.warnings.iter().map(String::as_str))
                .collect();
            if let Some(rep) = &cd.replicas {
                tip.extend(rep.warnings.iter().map(String::as_str));
            }
            if !tip.is_empty() {
                let tip = tip.into_iter().collect::<Vec<_>>().join(", ");
                glass::accessible_popover_text(ui, &resp, &tip);
            }
        }
    } else {
        ui.label(RichText::new("0").size(10.5).color(text_muted()));
    }
    ui.end_row();
}

fn show_sweep_summary_table(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    state: &mut SweepViewState,
    row_indices: &[usize],
    action: &mut AnalyticsAction,
) {
    // Only the visible rows are drawn, as a sweep can have thousands. Row 0 is the header.
    let row_height = ui.spacing().interact_size.y;
    let spacing = egui::vec2(8.0, 3.0);
    let selected_obs = state.selected_obs.clone();
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = spacing.y;
        ScrollArea::both()
            .id_salt("bundle_sweep_table_scroll")
            .max_height(state.table_height)
            .auto_shrink([false, true])
            .show_rows(ui, row_height, row_indices.len() + 1, |ui, visible| {
                egui::Grid::new("bundle_sweep_summary_grid")
                    .striped(true)
                    .start_row(visible.start)
                    .min_row_height(row_height)
                    .spacing(spacing)
                    .show(ui, |ui| {
                        for index in visible {
                            match index.checked_sub(1) {
                                None => render_sweep_header(ui, lang, state),
                                Some(row_pos) => {
                                    let row = &bundle.sweep_rows[row_indices[row_pos]];
                                    render_sweep_row(ui, bundle, row, &selected_obs, action);
                                }
                            }
                        }
                    });
            });
    });
}

fn render_sweep_header(ui: &mut Ui, lang: UiLang, state: &mut SweepViewState) {
    let headers = [
        (SweepSortColumn::Condition, lang.tr(Msg::BundleCondition)),
        (SweepSortColumn::Mean, lang.tr(Msg::BundleMeanSem)),
        (SweepSortColumn::Rhat, "R-hat"),
        (SweepSortColumn::MinNeff, "min n_eff"),
        (SweepSortColumn::Warnings, lang.tr(Msg::BundleWarnings)),
    ];
    for (col, title) in headers {
        let is_active = state.sort_col == col;
        let text = if is_active {
            let arrow = if state.sort_asc { "▲" } else { "▼" };
            format!("{title} {arrow}")
        } else {
            title.to_string()
        };
        let resp = ui.add(
            egui::Button::new(
                RichText::new(&text)
                    .size(10.0)
                    .strong()
                    .color(if is_active {
                        text_secondary()
                    } else {
                        text_muted()
                    }),
            )
            .frame(false),
        );
        glass::a11y_name(&resp, text);
        if resp.clicked() {
            state.toggle_sort(col);
        }
    }
    ui.end_row();
}
