use super::super::{Mode, Msg, UiLang};
use super::{plot, table};
use crate::ui::{glass, theme::*};
use egui::Ui;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Display {
    pub(super) condition: Option<String>,
    pub(super) selected_traces: BTreeSet<usize>,
    pub(super) selected_conditions: BTreeSet<String>,
    pub(super) metric: usize,
    pub(super) grouped: bool,
    pub(super) reset_plot: bool,
    pub(super) table: table::TableState,
}

impl Display {
    pub(super) fn for_data(mode: Mode, data: &Value) -> Self {
        let ideal = mode == Mode::Hydrogen
            && data["runs"]
                .as_array()
                .is_some_and(|rs| rs.iter().all(|row| row["measured_h2_mmol"].is_null()));
        Self {
            metric: usize::from(ideal),
            reset_plot: true,
            ..Self::default()
        }
    }

    fn plot_controls(&mut self, ui: &mut Ui, l: UiLang, mode: Mode, data: &Value) {
        let options = plot::metrics(mode, l);
        if self.metric >= options.len() {
            self.metric = 0;
        }
        let conditions: Vec<&str> = data["conditions"]
            .as_array()
            .map(|cs| cs.iter().filter_map(|c| c["condition"].as_str()).collect())
            .unwrap_or_default();
        ui.horizontal_wrapped(|ui| {
            for (i, (_, caption)) in options.iter().enumerate() {
                if ui.selectable_value(&mut self.metric, i, *caption).clicked() {
                    self.reset_plot = true;
                }
            }
            if mode != Mode::Transport && !conditions.is_empty() {
                let all_cond = l.tr(Msg::EnergyAllConditions);
                let current = self.condition.as_deref().unwrap_or(all_cond).to_owned();
                let prev = self.condition.clone();
                let label = l.tr(Msg::BundleCondition);
                let inner = labeled_combo_box(
                    ui,
                    label,
                    ("energy-condition", mode),
                    current,
                    Some(156.),
                    |ui| {
                        ui.selectable_value(&mut self.condition, None, all_cond);
                        for cond in &conditions {
                            ui.selectable_value(
                                &mut self.condition,
                                Some((*cond).to_owned()),
                                *cond,
                            );
                        }
                    },
                );
                glass::a11y_name(&inner.response, label);
                if self.condition != prev {
                    self.selected_traces.clear();
                    self.selected_conditions.clear();
                    self.table.page = 0;
                    self.reset_plot = true;
                }
            }
            if (!self.selected_traces.is_empty() || !self.selected_conditions.is_empty())
                && ui.button(l.tr(Msg::EnergyAll)).clicked()
            {
                self.selected_traces.clear();
                self.selected_conditions.clear();
                self.reset_plot = true;
            }
            if ui.button(l.tr(Msg::ZaoReset)).clicked() {
                self.reset_plot = true;
            }
        });
    }

    pub(super) fn show_transport_preview(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        preview: &super::super::transport::Preview,
    ) -> Option<(f64, f64)> {
        let mut apply_window = None;
        let height = (ui.available_height() * 0.62).clamp(220., 440.);
        egui::ScrollArea::vertical()
            .id_salt("energy-transport-preview")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                card_frame(false).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.colored_label(
                        amber(),
                        egui::RichText::new(l.tr(Msg::EnergyPreviewTitle)).strong(),
                    );
                    ui.add_space(4.);
                    ui.label(format!(
                        "{}: [{:.4}, {:.4}] (n = {}) · [{:.4}, {:.4}]",
                        l.tr(Msg::EnergyPreviewSpan),
                        preview.min_lag,
                        preview.max_lag,
                        preview.n_lags,
                        preview.requested_start,
                        preview.requested_stop,
                    ));
                    ui.add_space(6.);
                    if let Some((start, stop)) = preview.suggested_window {
                        ui.horizontal_wrapped(|ui| {
                            let label = format!(
                                "{} [{:.4}, {:.4}]",
                                l.tr(Msg::EnergyApplyWindow),
                                start,
                                stop
                            );
                            if ui
                                .add(
                                    egui::Button::new(egui::RichText::new(label).strong())
                                        .fill(accent_dim()),
                                )
                                .clicked()
                            {
                                apply_window = Some((start, stop));
                            }
                        });
                    } else {
                        ui.colored_label(rose(), l.tr(Msg::EnergyPreviewTooShort));
                    }
                });
                ui.add_space(8.);
                card_frame(false).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.plot_controls(ui, l, Mode::Transport, &preview.data);
                    ui.add_space(6.);
                    let metric = plot::metrics(Mode::Transport, l)[self.metric];
                    let mut plot_view = plot::PlotView {
                        mode: Mode::Transport,
                        data: &preview.data,
                        metric,
                        condition: None,
                        selected_traces: &mut self.selected_traces,
                        selected_conditions: &mut self.selected_conditions,
                        reset_view: &mut self.reset_plot,
                        height,
                    };
                    plot::show(ui, l, &mut plot_view);
                });
            });
        apply_window
    }

    fn apply_row_action(&mut self, action: table::RowAction) {
        match action {
            table::RowAction::None => {}
            table::RowAction::ToggleTrace(idx) => {
                if !self.selected_traces.remove(&idx) {
                    self.selected_traces.insert(idx);
                }
                self.reset_plot = true;
            }
            table::RowAction::ToggleCondition(cond) => {
                if self.condition.as_deref() == Some(cond.as_str()) {
                    self.condition = None;
                } else {
                    self.condition = Some(cond);
                }
                self.selected_traces.clear();
                self.selected_conditions.clear();
                self.table.page = 0;
                self.reset_plot = true;
            }
        }
    }

    pub(super) fn show(&mut self, ui: &mut Ui, l: UiLang, mode: Mode, data: &Value) {
        let rows = data[mode.table()].as_array().expect("study table");
        let height = (ui.available_height() * 0.44).clamp(200., 420.);
        egui::ScrollArea::vertical()
            .id_salt(("energy-results", mode))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.heading(l.tr(mode.title()));
                    if data["synthetic"] == true {
                        pill_badge(ui, l.tr(Msg::EnergySample), amber(), amber_dim());
                    }
                    ui.weak(data["source_name"].as_str().unwrap_or_default());
                    if mode == Mode::Transport {
                        ui.weak(format!("{} = {}", l.tr(Msg::EnergyLag), rows[0]["n_lags"]));
                    } else {
                        ui.weak(format!("n = {}", rows.len()));
                    }
                });
                ui.add_space(6.);
                card_frame(false).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.plot_controls(ui, l, mode, data);
                    ui.add_space(6.);
                    let metric = plot::metrics(mode, l)[self.metric];
                    let mut plot_view = plot::PlotView {
                        mode,
                        data,
                        metric,
                        condition: self.condition.as_deref(),
                        selected_traces: &mut self.selected_traces,
                        selected_conditions: &mut self.selected_conditions,
                        reset_view: &mut self.reset_plot,
                        height,
                    };
                    plot::show(ui, l, &mut plot_view);
                });
                ui.add_space(8.);
                ui.horizontal_wrapped(|ui| {
                    if mode != Mode::Transport {
                        let prev_grouped = self.grouped;
                        ui.selectable_value(&mut self.grouped, false, l.tr(Msg::EnergyRaw));
                        ui.selectable_value(&mut self.grouped, true, l.tr(Msg::EnergyGroups));
                        if self.grouped != prev_grouped {
                            self.table.page = 0;
                            self.table.sort_col = None;
                        }
                    } else {
                        ui.strong(l.tr(Msg::EnergyFit));
                    }
                });
                let records = if self.grouped {
                    data["conditions"].as_array().expect("groups")
                } else {
                    rows
                };
                let cols = columns(mode, l, self.grouped, data["options"]["project"] == true);
                let action = table::show(
                    ui,
                    l,
                    table::TableView {
                        rows: records,
                        columns: &cols,
                        grouped: self.grouped,
                        condition: if self.grouped {
                            None
                        } else {
                            self.condition.as_deref()
                        },
                        selected_traces: &self.selected_traces,
                        state: &mut self.table,
                    },
                );
                self.apply_row_action(action);
                if let Some(warnings) = data["warnings"].as_array().filter(|w| !w.is_empty()) {
                    ui.add_space(6.);
                    ui.colored_label(amber(), l.tr(Msg::EnergyChecks));
                    for warning in warnings.iter().take(10).filter_map(Value::as_str) {
                        ui.label(super::messages::warning(l, warning));
                    }
                    if warnings.len() > 10 {
                        ui.weak(format!("+ {} · results.json", warnings.len() - 10));
                    }
                }
            });
    }
}

#[cfg(test)]
pub(super) fn columns_for_test(
    mode: Mode,
    l: UiLang,
    groups: bool,
    project: bool,
) -> Vec<table::Column> {
    columns(mode, l, groups, project)
}

fn columns(mode: Mode, l: UiLang, groups: bool, project: bool) -> Vec<table::Column> {
    let mut cols = vec![("condition", l.tr(Msg::EnergyGroup))];
    match (mode, groups) {
        (Mode::Hydrogen, false) => cols.extend([
            ("run_id", l.tr(Msg::EnergyRun)),
            ("charge_c", "Q (C)"),
            ("energy_wh", "Wh"),
            ("ideal_h2_mmol", l.tr(Msg::EnergyIdeal)),
            ("measured_h2_mmol", l.tr(Msg::EnergyRecovered)),
            ("faradaic_efficiency_pct", "FE (%)"),
            ("measured_kwh_per_kg", "kWh/kg"),
            ("ideal_kwh_per_kg", "kWh/kg (FE 100%)"),
        ]),
        (Mode::Hydrogen, true) => cols.extend([
            ("runs", "n"),
            ("measured_runs", "n (H₂)"),
            ("positive_yield_runs", "n (H₂ > 0)"),
            ("mean_faradaic_efficiency_pct", "FE (%)"),
            ("sd_faradaic_efficiency_pct", "SD (pp)"),
            ("mean_measured_kwh_per_kg", "kWh/kg"),
            ("sd_measured_kwh_per_kg", "SD (kWh/kg)"),
            ("mean_ideal_kwh_per_kg", "kWh/kg (FE 100%)"),
        ]),
        (Mode::Battery, false) => {
            cols.extend([
                ("cell_id", l.tr(Msg::EnergyCell)),
                ("reference_ah", "Q₀ (Ah)"),
                ("last_cycle", l.tr(Msg::EnergyCycle)),
                ("last_retention_pct", l.tr(Msg::EnergyRetention)),
                ("mean_ce_pct", "CE (%)"),
                ("eol_cycle", l.tr(Msg::EnergyObserved)),
                ("interpolated_eol_cycle", "EOL (interp.)"),
            ]);
            if project {
                cols.extend([
                    ("projected_eol_cycle", l.tr(Msg::EnergyForecast)),
                    ("backtest_mae_pp", "MAE (pp)"),
                    ("projection_status", l.tr(Msg::EnergyFit)),
                ]);
            }
        }
        (Mode::Battery, true) => cols.extend([
            ("n_cells", "n"),
            ("n_observed", l.tr(Msg::EnergyObserved)),
            ("n_right_censored", l.tr(Msg::EnergyCensored)),
            ("km_median_detection_cycle", "KM 50%"),
            ("km_status", "KM"),
        ]),
        (Mode::Her, false) => cols.extend([
            ("site_id", l.tr(Msg::EnergySite)),
            ("delta_e_ev", "ΔE (eV)"),
            ("delta_g_ev", "ΔG (eV)"),
            ("lower_ev", "ΔG−u"),
            ("upper_ev", "ΔG+u"),
            ("abs_delta_g_ev", "|ΔG|"),
        ]),
        (Mode::Her, true) => cols.extend([
            ("sites", "n"),
            ("closest_site_id", l.tr(Msg::EnergySite)),
            ("closest_abs_delta_g_ev", "min |ΔG| (eV)"),
            ("nominal_ties", "n (min)"),
            ("spans_zero_sites", "n (ΔG ± u ∋ 0)"),
        ]),
        (Mode::Transport, _) => {
            cols = vec![
                ("component", l.tr(Msg::EnergyFit)),
                ("n_lags", "n"),
                ("first_lag", l.tr(Msg::EnergyFirst)),
                ("last_lag", l.tr(Msg::EnergyLast)),
                ("r_squared", "R²"),
                ("sigma", "σ"),
                ("sigma_trim_start", "σ (−25% L)"),
                ("sigma_trim_end", "σ (−25% R)"),
                ("sensitivity_pct", l.tr(Msg::EnergyChanges)),
            ]
        }
    }
    cols
}
