use super::super::{Mode, Msg, UiLang};
use crate::ui::theme::{amber, labeled_combo_box, plot_series, text_muted};
use egui::{Button, RichText, Ui};
use egui_plot::{HLine, Line, LineStyle, Plot, PlotUi, Points};
use serde_json::Value;
use std::collections::BTreeSet;

pub(super) fn max_traces(mode: Mode) -> usize {
    if mode == Mode::Her {
        24
    } else {
        32
    }
}

pub(super) fn label(row: &Value, l: UiLang) -> String {
    if let Some(component) = row["component"].as_str() {
        return l
            .tr(if component == "self" {
                Msg::EnergySelf
            } else {
                Msg::EnergyCollective
            })
            .into();
    }
    let name = ["run_id", "site_id", "cell_id"]
        .iter()
        .find_map(|key| row[*key].as_str())
        .unwrap_or("");
    let condition = row["condition"].as_str().unwrap_or("");
    format!("{condition} · {name}").chars().take(60).collect()
}

pub(super) fn series_label(row: &Value, l: UiLang, index: usize) -> String {
    format!("{} · {}", index + 1, label(row, l))
}

pub(super) fn metrics(mode: Mode, l: UiLang) -> Vec<(&'static str, &'static str)> {
    match mode {
        Mode::Hydrogen => vec![
            ("measured_h2_mmol", l.tr(Msg::EnergyRecovered)),
            ("ideal_h2_mmol", l.tr(Msg::EnergyIdeal)),
            ("energy_wh", l.tr(Msg::EnergyPower)),
            ("current_a", "I (A)"),
            ("stack_voltage_v", "U (V)"),
        ],
        Mode::Battery => vec![
            ("retention_pct", l.tr(Msg::EnergyRetention)),
            ("discharge_ah", l.tr(Msg::EnergyCapacity)),
            ("ce_pct", "CE (%)"),
            ("survival_pct", l.tr(Msg::EnergySurvival)),
        ],
        Mode::Her => vec![("delta_g_ev", "ΔG (eV)")],
        Mode::Transport => vec![("msd", "MSD"), ("sigma_lag", "σ(t)")],
    }
}

fn site(plot: &mut PlotUi<'_>, l: UiLang, row: &Value, index: usize, slot: usize) {
    let x = slot as f64 + 1.;
    let v = |key: &str| row[key].as_f64().expect("validated site energy");
    let name = series_label(row, l, index);
    let color = plot_series(index);
    plot.line(
        Line::new(name.clone(), vec![[x, v("lower_ev")], [x, v("upper_ev")]])
            .color(color)
            .width(2.),
    );
    plot.points(
        Points::new(name, vec![[x, v("delta_g_ev")]])
            .radius(5.)
            .color(color),
    );
}

fn draw_series(
    plot: &mut PlotUi<'_>,
    row: &Value,
    keys: (&str, &str),
    l: UiLang,
    index: usize,
) -> bool {
    let Some(series) = row["series"].as_array() else {
        return false;
    };
    let mut segment = Vec::new();
    let mut singles = Vec::new();
    let name = series_label(row, l, index);
    let color = plot_series(index);
    let mut available = false;
    let mut fit = Vec::new();
    let mut event = None;
    for point in series.iter().chain(std::iter::once(&Value::Null)) {
        if let (Some(x), Some(y)) = (point[keys.0].as_f64(), point[keys.1].as_f64()) {
            segment.push([x, y]);
            available = true;
            if keys.1 == "retention_pct" && row["eol_cycle"].as_f64() == Some(x) {
                event = Some([x, y]);
            }
            if keys.1 == "msd" {
                if let Some(f) = point["fitted_msd"].as_f64() {
                    fit.push([x, f]);
                }
            }
        } else if segment.len() == 1 {
            singles.append(&mut segment);
        } else if !segment.is_empty() {
            let points = std::mem::take(&mut segment);
            plot.line(Line::new(name.clone(), points).color(color).width(2.5));
        }
    }
    if !singles.is_empty() {
        plot.points(Points::new(name.clone(), singles).color(color).radius(3.5));
    }
    if !fit.is_empty() {
        plot.line(
            Line::new(format!("{} · {name}", l.tr(Msg::EnergyFit)), fit)
                .style(LineStyle::dashed_dense())
                .color(color)
                .width(1.5),
        );
    }
    if let Some(p) = event {
        plot.points(
            Points::new(l.tr(Msg::EnergyObserved), vec![p])
                .color(amber())
                .radius(5.),
        );
    }
    available
}

pub(super) fn survival_step_points(series: &[Value]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut steps = Vec::new();
    let mut obs = Vec::new();
    let mut prev_y: Option<f64> = None;
    for point in series {
        if let (Some(x), Some(y)) = (point["cycle"].as_f64(), point["survival_pct"].as_f64()) {
            if let Some(py) = prev_y {
                steps.push([x, py]);
            }
            steps.push([x, y]);
            obs.push([x, y]);
            prev_y = Some(y);
        }
    }
    (steps, obs)
}

fn draw_survival(plot: &mut PlotUi<'_>, cond: &Value, index: usize) -> bool {
    let Some(series) = cond["series"].as_array() else {
        return false;
    };
    let (steps, obs) = survival_step_points(series);
    if obs.is_empty() {
        return false;
    }
    let name = cond["condition"].as_str().unwrap_or_default().to_owned();
    let color = plot_series(index);
    if steps.len() >= 2 {
        plot.line(Line::new(name.clone(), steps).color(color).width(2.5));
    }
    if obs.len() < 100 {
        plot.points(Points::new(name, obs).color(color).radius(3.5));
    }
    true
}

pub(super) struct PlotView<'a> {
    pub(super) mode: Mode,
    pub(super) data: &'a Value,
    pub(super) metric: (&'static str, &'static str),
    pub(super) condition: Option<&'a str>,
    pub(super) selected_traces: &'a mut BTreeSet<usize>,
    pub(super) selected_conditions: &'a mut BTreeSet<String>,
    pub(super) reset_view: &'a mut bool,
    pub(super) height: f32,
}

fn toggle_set<T: Ord>(set: &mut BTreeSet<T>, key: T) {
    if !set.remove(&key) {
        set.insert(key);
    }
}

fn matching_indices(rows: &[Value], condition: Option<&str>) -> Vec<usize> {
    rows.iter()
        .enumerate()
        .filter(|(_, row)| condition.is_none_or(|c| row["condition"].as_str() == Some(c)))
        .map(|(i, _)| i)
        .collect()
}

fn trace_picker(
    ui: &mut Ui,
    l: UiLang,
    rows: &[Value],
    matching: &[usize],
    view: &mut PlotView<'_>,
) {
    let label = l.tr(Msg::EnergyTrace);
    let all = l.tr(Msg::EnergyAll);
    let selected = &mut *view.selected_traces;
    let title = match selected.len() {
        0 => all.to_owned(),
        1 => selected
            .first()
            .and_then(|&i| rows.get(i).map(|row| series_label(row, l, i)))
            .unwrap_or_default(),
        n => format!("{label} × {n}"),
    };
    let inner = labeled_combo_box(
        ui,
        label,
        ("energy-trace", view.mode),
        title,
        Some(164.),
        |ui| {
            if ui.selectable_label(selected.is_empty(), all).clicked() {
                selected.clear();
                *view.reset_view = true;
            }
            egui::ScrollArea::vertical().max_height(225.).show_rows(
                ui,
                ui.spacing().interact_size.y,
                matching.len(),
                |ui, range| {
                    for &i in &matching[range] {
                        if ui
                            .selectable_label(selected.contains(&i), series_label(&rows[i], l, i))
                            .clicked()
                        {
                            toggle_set(selected, i);
                            *view.reset_view = true;
                        }
                    }
                },
            );
        },
    );
    crate::ui::glass::a11y_name(&inner.response, label);
}

fn legend_and_active_traces(
    ui: &mut Ui,
    l: UiLang,
    rows: &[Value],
    view: &mut PlotView<'_>,
) -> (Vec<usize>, bool) {
    let limit = max_traces(view.mode);
    let matching = matching_indices(rows, view.condition);
    let mut legend_ids: Vec<usize> = matching.iter().copied().take(limit).collect();
    for &idx in view.selected_traces.iter() {
        if idx < rows.len()
            && view
                .condition
                .is_none_or(|c| rows[idx]["condition"].as_str() == Some(c))
            && !legend_ids.contains(&idx)
        {
            legend_ids.push(idx);
        }
    }
    ui.horizontal_wrapped(|ui| {
        trace_picker(ui, l, rows, &matching, view);
        for &i in &legend_ids {
            let active = view.selected_traces.is_empty() || view.selected_traces.contains(&i);
            let color = if active { plot_series(i) } else { text_muted() };
            let chip = Button::selectable(
                view.selected_traces.contains(&i),
                RichText::new(series_label(&rows[i], l, i)).color(color),
            )
            .corner_radius(6.);
            if ui.add(chip).clicked() {
                toggle_set(view.selected_traces, i);
                *view.reset_view = true;
            }
        }
        if view.metric.0 == "retention_pct" {
            ui.colored_label(
                amber(),
                format!("{} · {}%", l.tr(Msg::EnergyObserved), view.data["eol_pct"]),
            );
        }
    });
    let active: Vec<usize> = if view.selected_traces.is_empty() {
        matching.iter().copied().take(limit).collect()
    } else {
        legend_ids
            .into_iter()
            .filter(|i| view.selected_traces.contains(i))
            .collect()
    };
    let truncated = view.selected_traces.is_empty() && matching.len() > limit;
    (active, truncated)
}

fn legend_and_active_conditions(
    ui: &mut Ui,
    conditions: &[Value],
    view: &mut PlotView<'_>,
) -> (Vec<usize>, bool) {
    let limit = max_traces(view.mode);
    let matching = matching_indices(conditions, view.condition);
    let legend_ids: Vec<usize> = matching.iter().copied().take(limit).collect();
    ui.horizontal_wrapped(|ui| {
        for &i in &legend_ids {
            let name = conditions[i]["condition"].as_str().unwrap_or_default();
            let active =
                view.selected_conditions.is_empty() || view.selected_conditions.contains(name);
            let color = if active { plot_series(i) } else { text_muted() };
            let chip = Button::selectable(
                view.selected_conditions.contains(name),
                RichText::new(name).color(color),
            )
            .corner_radius(6.);
            if ui.add(chip).clicked() {
                toggle_set(view.selected_conditions, name.to_owned());
                *view.reset_view = true;
            }
        }
    });
    let active: Vec<usize> = if view.selected_conditions.is_empty() {
        legend_ids
    } else {
        legend_ids
            .into_iter()
            .filter(|&i| {
                let name = conditions[i]["condition"].as_str().unwrap_or_default();
                view.selected_conditions.contains(name)
            })
            .collect()
    };
    let truncated = view.selected_conditions.is_empty() && matching.len() > limit;
    (active, truncated)
}

pub(super) fn show(ui: &mut Ui, l: UiLang, view: &mut PlotView<'_>) {
    let survival = view.mode == Mode::Battery && view.metric.0 == "survival_pct";
    let rows = view.data[view.mode.table()]
        .as_array()
        .expect("validated results");
    let conditions = view.data["conditions"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let (x, x_label) = match view.mode {
        Mode::Hydrogen => ("elapsed_s", Msg::EnergyTime),
        Mode::Her => ("", Msg::EnergySite),
        Mode::Battery => ("cycle", Msg::EnergyCycle),
        Mode::Transport => ("lag_time", Msg::EnergyLag),
    };
    let (active, truncated) = if survival {
        legend_and_active_conditions(ui, conditions, view)
    } else {
        legend_and_active_traces(ui, l, rows, view)
    };
    let zoom_mod = ui.input(|i| {
        i.modifiers.ctrl || i.modifiers.command || i.modifiers.shift || i.zoom_delta() != 1.0
    });
    let mut plot = Plot::new((
        "energy-plot",
        view.mode,
        view.metric.0,
        view.data["source_sha256"].as_str(),
    ))
    .height(view.height)
    .grid_spacing(25.0..=120.0)
    .allow_scroll(false)
    .allow_zoom(zoom_mod)
    .allow_drag(true)
    .allow_boxed_zoom(true)
    .x_axis_label(l.tr(x_label))
    .y_axis_label(view.metric.1);
    if *view.reset_view {
        plot = plot.reset();
        *view.reset_view = false;
    }
    let mut available = false;
    plot.show(ui, |p| {
        if let Some(threshold) = view.data["eol_pct"]
            .as_f64()
            .filter(|_| view.metric.0 == "retention_pct")
        {
            p.hline(
                HLine::new(format!("{threshold}%"), threshold)
                    .style(LineStyle::dashed_dense())
                    .color(amber()),
            );
        }
        if view.mode == Mode::Her {
            p.hline(HLine::new("ΔG = 0", 0.).color(amber()));
        }
        if survival {
            for &i in &active {
                available |= draw_survival(p, &conditions[i], i);
            }
        } else {
            for (slot, &i) in active.iter().enumerate() {
                if view.mode == Mode::Her {
                    site(p, l, &rows[i], i, slot);
                    available = true;
                } else {
                    available |= draw_series(p, &rows[i], (x, view.metric.0), l, i);
                }
            }
        }
    });
    if !available {
        let empty = l.tr(Msg::EnergyEmpty);
        let resp = ui.weak(empty);
        crate::ui::glass::a11y_live_region(&resp, false, empty);
    }
    if truncated {
        ui.weak(l.tr(Msg::EnergyCases));
    }
}
