//! Inline `egui_plot` response chart (`mean ± SEM` vs swept parameter) for the bundle panel.

use std::collections::BTreeMap;

use egui::{Color32, RichText, Ui};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoint, Points};

use crate::studio::bundle::{BundleRunContext, SweepConditionMetric};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, emerald, text_muted};

use super::bundle_panel::format_param;
use super::bundle_sweep_state::SweepViewState;
use super::AnalyticsAction;

const RESPONSE_PLOT_HEIGHT: f32 = 124.0;
const MAX_ERROR_BARS: usize = 512;
const CLICK_HIT_RADIUS_PX: f32 = 24.0;

struct PlottedCondition {
    condition_index: usize,
    x: f64,
    y: f64,
    sem: Option<f64>,
    has_warnings: bool,
    is_active: bool,
}

fn curve_palette(index: usize) -> Color32 {
    let dark = crate::ui::themes::pal().dark;
    let colors = if dark {
        [
            accent(),
            Color32::from_rgb(110, 200, 255),
            Color32::from_rgb(186, 140, 255),
            Color32::from_rgb(251, 146, 60),
            Color32::from_rgb(244, 114, 182),
        ]
    } else {
        [
            accent(),
            Color32::from_rgb(0, 110, 220),
            Color32::from_rgb(124, 58, 220),
            Color32::from_rgb(214, 96, 10),
            Color32::from_rgb(190, 24, 93),
        ]
    };
    colors[index % colors.len()]
}

fn short_axis_name(path: &str) -> &str {
    path.rsplit('.').next().unwrap_or(path)
}

fn group_plotted_points(
    bundle: &BundleRunContext,
    state: &SweepViewState,
    filtered_indices: &[usize],
) -> BTreeMap<String, Vec<PlottedCondition>> {
    let secondary_axes: Vec<&str> = bundle
        .parameter_axes
        .iter()
        .map(|a| a.path.as_str())
        .filter(|&p| p != state.x_axis)
        .collect();
    let default_metric = SweepConditionMetric::default();
    let mut groups: BTreeMap<String, Vec<PlottedCondition>> = BTreeMap::new();

    for &row_idx in filtered_indices {
        let row = &bundle.sweep_rows[row_idx];
        let Some(x) = row
            .params
            .get(&state.x_axis)
            .copied()
            .filter(|v| v.is_finite())
        else {
            continue;
        };
        let metric = row
            .metrics
            .get(&state.selected_obs)
            .unwrap_or(&default_metric);
        let Some(y) = metric.mean.filter(|v| v.is_finite()) else {
            continue;
        };
        let sem = metric.sem.filter(|s| s.is_finite() && *s > 0.0);
        let group_label = if secondary_axes.is_empty() {
            state.selected_obs.clone()
        } else {
            secondary_axes
                .iter()
                .filter_map(|&ax| {
                    row.params
                        .get(ax)
                        .map(|&v| format!("{}={}", short_axis_name(ax), format_param(v)))
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        groups
            .entry(group_label)
            .or_default()
            .push(PlottedCondition {
                condition_index: row.condition_index,
                x,
                y,
                sem,
                has_warnings: metric.warning_count > 0,
                is_active: row.condition_index == bundle.condition_index,
            });
    }

    for pts in groups.values_mut() {
        pts.sort_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then_with(|| a.condition_index.cmp(&b.condition_index))
        });
    }
    groups
}

fn next_run_for_condition(bundle: &BundleRunContext, condition_index: usize) -> usize {
    bundle
        .conditions
        .iter()
        .find(|c| c.condition_index == condition_index)
        .and_then(|c| {
            c.runs
                .iter()
                .find(|r| r.run_index == bundle.run_index)
                .or_else(|| c.runs.first())
        })
        .map_or(0, |r| r.run_index)
}

/// Renders an inline `egui_plot` response chart (`mean ± SEM` vs selected X-axis parameter)
/// and emits `AnalyticsAction::SelectBundleRun` when a plotted point is primary-clicked.
pub(super) fn show_sweep_response_plot(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    state: &SweepViewState,
    filtered_indices: &[usize],
    action: &mut AnalyticsAction,
) {
    if state.x_axis.is_empty() || bundle.parameter_axes.is_empty() {
        return;
    }
    let groups = group_plotted_points(bundle, state, filtered_indices);
    let total_points: usize = groups.values().map(Vec::len).sum();
    if total_points == 0 {
        ui.label(
            RichText::new(lang.tr(Msg::NoData))
                .size(10.0)
                .color(text_muted()),
        );
        return;
    }

    let x_label = short_axis_name(&state.x_axis);
    let show_legend = groups.len() > 1;
    let draw_error_bars = total_points <= MAX_ERROR_BARS;

    let mut plot = Plot::new("bundle_sweep_response_plot")
        .height(RESPONSE_PLOT_HEIGHT)
        .y_axis_min_width(36.0)
        .x_axis_label(x_label)
        .y_axis_label(&state.selected_obs);
    if show_legend {
        plot = plot.legend(Legend::default());
    }

    let resp = plot.show(ui, |plot_ui| {
        let mut warn_pts = Vec::new();
        let mut active_pts = Vec::new();

        for (group_idx, (label, pts)) in groups.iter().enumerate() {
            let color = curve_palette(group_idx);
            if pts.len() >= 2 {
                let line_pts: Vec<[f64; 2]> = pts.iter().map(|p| [p.x, p.y]).collect();
                plot_ui.line(Line::new(label.as_str(), line_pts).color(color).width(1.5));
            }
            if draw_error_bars {
                for p in pts {
                    if let Some(sem) = p.sem {
                        let bar_color = if p.has_warnings {
                            amber().gamma_multiply(0.85)
                        } else {
                            color.gamma_multiply(0.75)
                        };
                        plot_ui.line(
                            Line::new("", vec![[p.x, p.y - sem], [p.x, p.y + sem]])
                                .color(bar_color)
                                .width(1.2),
                        );
                    }
                }
            }
            let normal_pts: Vec<[f64; 2]> = pts
                .iter()
                .filter(|p| !p.has_warnings && !p.is_active)
                .map(|p| [p.x, p.y])
                .collect();
            if !normal_pts.is_empty() {
                plot_ui.points(
                    Points::new(label.as_str(), normal_pts)
                        .color(color)
                        .radius(3.5),
                );
            }
            for p in pts {
                if p.has_warnings {
                    warn_pts.push([p.x, p.y]);
                }
                if p.is_active {
                    active_pts.push([p.x, p.y]);
                }
            }
        }

        if !warn_pts.is_empty() {
            plot_ui.points(
                Points::new(lang.tr(Msg::BundleWarnings), warn_pts)
                    .color(amber())
                    .shape(MarkerShape::Diamond)
                    .radius(4.5),
            );
        }
        if !active_pts.is_empty() {
            plot_ui.points(
                Points::new(lang.tr(Msg::BundleCondition), active_pts)
                    .color(emerald())
                    .shape(MarkerShape::Circle)
                    .radius(6.0),
            );
        }
    });

    handle_response_plot_click(bundle, &groups, &resp, action);
}

fn handle_response_plot_click(
    bundle: &BundleRunContext,
    groups: &BTreeMap<String, Vec<PlottedCondition>>,
    resp: &egui_plot::PlotResponse<()>,
    action: &mut AnalyticsAction,
) {
    let plot_resp = &resp.response;
    if !plot_resp.clicked_by(egui::PointerButton::Primary) || plot_resp.dragged() {
        return;
    }
    let Some(click_pos) = plot_resp.interact_pointer_pos() else {
        return;
    };
    let mut best: Option<(f32, usize)> = None;
    for pts in groups.values() {
        for p in pts {
            let screen = resp
                .transform
                .position_from_point(&PlotPoint::new(p.x, p.y));
            let dist = screen.distance(click_pos);
            if dist <= CLICK_HIT_RADIUS_PX && best.is_none_or(|(d, _)| dist < d) {
                best = Some((dist, p.condition_index));
            }
        }
    }
    if let Some((_, cond_idx)) = best {
        if cond_idx != bundle.condition_index {
            *action = AnalyticsAction::SelectBundleRun {
                condition_index: cond_idx,
                run_index: next_run_for_condition(bundle, cond_idx),
            };
        }
    }
}
