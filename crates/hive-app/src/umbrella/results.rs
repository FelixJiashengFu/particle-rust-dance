//! Native inspection of a validated WHAM profile and optional checks for the same data.
pub(super) mod baseline;
mod chart;
mod chart_input;
mod checks;
mod inspect;
mod tables;
#[cfg(test)]
mod tests;
mod window_table;

use super::tr;
use crate::ui::{i18n::UiLang, theme};
use baseline::Baseline;
use egui::{Pos2, RichText, Ui};
use hive_analytics::umbrella::WindowHistogram;
use serde_json::Value;
use std::collections::BTreeSet;

pub(super) struct ResultsInput<'a> {
    pub profile: &'a Value,
    pub histograms: &'a [WindowHistogram],
    pub mbar: Option<&'a Value>,
    pub analytic: Option<&'a Value>,
    pub baseline: Option<&'a Baseline>,
    pub all_windows: &'a [String],
    pub excluded: &'a BTreeSet<String>,
}

#[derive(Default)]
pub(super) struct ResultsAction {
    pub pin_baseline: bool,
    pub clear_baseline: bool,
    pub toggle_window: Option<String>,
}

#[derive(Clone, Copy, Default)]
struct Bin {
    center: f64,
    count: u64,
    windows: u64,
    energy: Option<f64>,
    probability: Option<f64>,
    interval: Option<(f64, f64)>,
    mbar: Option<f64>,
    mbar_probability: Option<f64>,
    ess: Option<f64>,
    analytic: Option<f64>,
}

fn rows(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn num(value: &Value) -> Option<f64> {
    value.as_f64().filter(|x| x.is_finite())
}

fn display(v: Option<f64>) -> String {
    let Some(x) = v else { return "—".into() };
    if x == 0.0 {
        return "0".into();
    }
    if !(0.001..10_000.).contains(&x.abs()) {
        return format!("{x:.3e}");
    }
    format!("{x:.5}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .into()
}

fn collect_bins(profile: &Value, mbar: &Value, analytic: &Value) -> Vec<Bin> {
    let mut bins: Vec<_> = rows(&profile["bins"])
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let count = row["count"].as_u64().unwrap_or_default();
            let center = num(&row["center"]).unwrap_or_default();
            if count == 0 {
                return Bin {
                    center,
                    ..Bin::default()
                };
            }
            let ci = &profile["bootstrap"]["intervals"][i];
            let mb = &mbar["bins"][i];
            let exact_bin = num(&mb["center"]) == Some(center) && mb["count"] == count;
            Bin {
                center,
                count,
                windows: row["contributing_windows"].as_u64().unwrap_or_default(),
                energy: num(&row["free_energy_kbt"]),
                probability: num(&row["probability"]),
                interval: num(&ci["lower_kbt"])
                    .zip(num(&ci["upper_kbt"]))
                    .filter(|(lo, hi)| lo <= hi),
                mbar: num(&mb["free_energy_kbt"]).filter(|_| exact_bin),
                mbar_probability: num(&mb["probability"]).filter(|_| exact_bin),
                ess: num(&mb["kish_ess"]).filter(|_| exact_bin),
                analytic: None,
            }
        })
        .collect();
    if let Some(offset) = num(&analytic["subtracted_offset_kbt"]) {
        for row in rows(&analytic["bins"]) {
            let Some((x, y)) = num(&row["center_nm"]).zip(num(&row["reference_kbt"])) else {
                continue;
            };
            if let Ok(i) = bins.binary_search_by(|b| b.center.total_cmp(&x)) {
                if bins[i].count > 0 && (y + offset).is_finite() {
                    bins[i].analytic = Some(y + offset);
                }
            }
        }
    }
    bins
}

fn nearest_bin_by_cv(bins: &[Value], cv: f64, require_occupied: bool) -> Option<usize> {
    bins.iter()
        .enumerate()
        .filter(|(_, row)| !require_occupied || row["count"].as_u64().unwrap_or_default() > 0)
        .filter_map(|(i, row)| num(&row["center"]).map(|c| (i, (c - cv).abs())))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

pub(super) struct Results {
    probability: bool,
    band: bool,
    mbar: bool,
    analytic: bool,
    show_baseline: bool,
    window_histograms: bool,
    selected_window: Option<String>,
    cursor: usize,
    anchor: Option<usize>,
    zoom_x: Option<(f64, f64)>,
    zoom_y: Option<(f64, f64)>,
    drag_start: Option<Pos2>,
    table: tables::TableState,
}

impl Results {
    pub(super) fn new() -> Self {
        Self {
            probability: false,
            band: true,
            mbar: true,
            analytic: true,
            show_baseline: true,
            window_histograms: false,
            selected_window: None,
            cursor: 0,
            anchor: None,
            zoom_x: None,
            zoom_y: None,
            drag_start: None,
            table: tables::TableState::default(),
        }
    }

    pub(super) fn reset_for_new_dataset(&mut self) {
        let show_baseline = self.show_baseline;
        *self = Self::new();
        self.show_baseline = show_baseline;
    }

    pub(super) fn is_zoomed(&self) -> bool {
        self.zoom_x.is_some() || self.zoom_y.is_some()
    }

    pub(super) fn reset_view(&mut self) {
        self.zoom_x = None;
        self.zoom_y = None;
        self.drag_start = None;
    }

    pub(super) fn ensure_cv_visible(&mut self, cv: f64, domain: (f64, f64)) {
        let Some((lo, hi)) = self.zoom_x else { return };
        if cv >= lo && cv <= hi {
            return;
        }
        let span = (hi - lo).min(domain.1 - domain.0);
        let new_lo = (cv - span * 0.5).clamp(domain.0, (domain.1 - span).max(domain.0));
        self.zoom_x = Some((new_lo, new_lo + span));
    }

    pub(super) fn reconcile(&mut self, old: Option<&Value>, new: &Value) {
        let new_bins = rows(&new["bins"]);
        if new_bins.is_empty() {
            return;
        }
        let old_bins = old.map(|p| rows(&p["bins"])).unwrap_or_default();
        let old_cursor_cv = old_bins.get(self.cursor).and_then(|r| num(&r["center"]));
        let old_anchor_cv = self
            .anchor
            .and_then(|i| old_bins.get(i))
            .and_then(|r| num(&r["center"]));
        if let Some(cv) = old_cursor_cv {
            if let Some(i) = nearest_bin_by_cv(new_bins, cv, false) {
                self.cursor = i;
            }
        } else {
            self.cursor = self.cursor.min(new_bins.len() - 1);
        }
        if let Some(cv) = old_anchor_cv {
            self.anchor = nearest_bin_by_cv(new_bins, cv, true);
        } else if self.anchor.is_some_and(|i| {
            new_bins
                .get(i)
                .is_none_or(|b| b["count"].as_u64().unwrap_or(0) == 0)
        }) {
            self.anchor = None;
        }
        if let Some(sel) = &self.selected_window {
            let still_present = rows(&new["windows"])
                .iter()
                .any(|w| w["label"].as_str() == Some(sel.as_str()));
            if !still_present {
                self.selected_window = None;
            }
        }
        self.drag_start = None;
    }

    fn initialize(&mut self, bins: &[Bin], profile: &Value) {
        if self
            .anchor
            .is_some_and(|i| bins.get(i).is_some_and(|b| b.count > 0))
        {
            self.cursor = self.cursor.min(bins.len() - 1);
            return;
        }
        self.anchor = profile["bootstrap"]["reference_bin"]
            .as_u64()
            .map(|i| i as usize)
            .filter(|&i| bins.get(i).is_some_and(|b| b.count > 0))
            .or_else(|| bins.iter().position(|b| b.energy == Some(0.0)))
            .or_else(|| bins.iter().position(|b| b.count > 0));
        self.cursor = (0..bins.len())
            .filter(|&i| bins[i].count > 0)
            .min_by_key(|&i| i.abs_diff(bins.len() / 2))
            .unwrap_or_default();
    }

    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        lang: UiLang,
        input: &ResultsInput<'_>,
    ) -> ResultsAction {
        let mut action = ResultsAction::default();
        let bins = collect_bins(
            input.profile,
            input.mbar.unwrap_or(&Value::Null),
            input.analytic.unwrap_or(&Value::Null),
        );
        if bins.is_empty() {
            return action;
        }
        self.initialize(&bins, input.profile);
        let unit = match input.profile["unit"].as_str() {
            Some("angstrom") => "Å",
            Some("1") => "",
            other => other.unwrap_or(""),
        };
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.controls(ui, lang, &bins, input, &mut action);
            chart::show(ui, lang, self, input, &bins, unit);
            self.inspect(ui, lang, &bins, input.baseline, unit);
            checks::bootstrap(ui, lang, input.profile, &bins);
        });
        checks::warnings(ui, lang, input.profile);
        if let Some(mb) = input.mbar {
            checks::mbar(ui, lang, mb);
        }
        if let Some(reference) = input.analytic {
            checks::analytic(ui, lang, reference);
        }
        tables::show(ui, lang, input, &bins, self, &mut action);
        action
    }

    fn controls(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        bins: &[Bin],
        input: &ResultsInput<'_>,
        action: &mut ResultsAction,
    ) {
        let prev_prob = self.probability;
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.probability,
                false,
                tr(
                    l,
                    "Free energy",
                    "自由能",
                    "Énergie libre",
                    "Freie Energie",
                    "Вільна енергія",
                ),
            );
            ui.selectable_value(
                &mut self.probability,
                true,
                tr(
                    l,
                    "Probability mass",
                    "概率质量",
                    "Masse de probabilité",
                    "Wahrscheinlichkeit",
                    "Імовірність",
                ),
            );
            ui.add_space(6.);
            ui.colored_label(
                theme::plot_series(0),
                RichText::new(if self.probability {
                    "WHAM · P"
                } else {
                    "WHAM · F / kBT"
                })
                .strong(),
            );
            if !self.probability && bins.iter().any(|b| b.interval.is_some()) {
                ui.checkbox(&mut self.band, "95%");
            }
            if !input.histograms.is_empty() {
                ui.checkbox(
                    &mut self.window_histograms,
                    tr(
                        l,
                        "Window histograms",
                        "分窗口直方图",
                        "Histogrammes",
                        "Fenster-Histogramme",
                        "Гістограми вікон",
                    ),
                );
            }
            if bins.iter().any(|b| b.mbar.is_some()) {
                ui.checkbox(
                    &mut self.mbar,
                    RichText::new("PyMBAR").color(theme::plot_series(1)),
                );
            }
            if !self.probability && bins.iter().any(|b| b.analytic.is_some()) {
                let name = tr(
                    l,
                    "Analytic",
                    "解析参考",
                    "Analytique",
                    "Analytisch",
                    "Аналітично",
                );
                ui.checkbox(
                    &mut self.analytic,
                    RichText::new(name).color(theme::plot_series(2)),
                );
            }
            if let Some(base) = input.baseline {
                ui.checkbox(
                    &mut self.show_baseline,
                    RichText::new(&base.label).color(theme::plot_series(3)),
                );
            }
            self.action_buttons(ui, l, input.baseline.is_some(), action);
        });
        if self.probability != prev_prob {
            self.zoom_y = None;
        }
    }

    fn action_buttons(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        has_baseline: bool,
        action: &mut ResultsAction,
    ) {
        if ui
            .small_button(tr(
                l,
                "Pin baseline",
                "固定基线",
                "Épingler référence",
                "Basis anheften",
                "Закріпити базу",
            ))
            .clicked()
        {
            action.pin_baseline = true;
        }
        if has_baseline
            && ui
                .small_button(tr(
                    l,
                    "Clear baseline",
                    "清除基线",
                    "Effacer référence",
                    "Basis löschen",
                    "Очистити базу",
                ))
                .clicked()
        {
            action.clear_baseline = true;
        }
        if self.is_zoomed()
            && ui
                .small_button(tr(
                    l,
                    "Reset view",
                    "重置视图",
                    "Réinitialiser vue",
                    "Ansicht zurücksetzen",
                    "Скинути вигляд",
                ))
                .clicked()
        {
            self.reset_view();
        }
    }
}
