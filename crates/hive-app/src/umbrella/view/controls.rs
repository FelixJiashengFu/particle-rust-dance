use super::{
    study::{DiscardMode, UNITS},
    Panel, Picker, Source,
};
use crate::ui::{
    i18n::{Msg, UiLang},
    theme,
};
use egui::{Button, DragValue, RichText, Ui};

fn number(ui: &mut Ui, label: &str, field: DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(field).labelled_by(id);
    });
}

fn well(l: UiLang) -> &'static str {
    l.tr(Msg::UmbrellaDoubleWell)
}
fn pair(l: UiLang) -> &'static str {
    l.tr(Msg::UmbrellaConfinedLjPair)
}

impl Panel {
    pub(super) fn source_label(&self, ui: &mut Ui, l: UiLang, source: &Source) {
        ui.horizontal_wrapped(|ui| match source {
            Source::File(path) => {
                let name = ui.strong(path.file_name().unwrap_or_default().to_string_lossy());
                crate::ui::glass::accessible_popover_text(ui, &name, &path.to_string_lossy());
            }
            _ => {
                ui.strong(if *source == Source::Well {
                    well(l)
                } else {
                    pair(l)
                });
                ui.weak(format!("{} · OpenMM 300 K", l.tr(Msg::EnergySample)));
            }
        });
    }

    fn choose_source(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            for (source, name) in [(Source::Well, well(l)), (Source::Pair, pair(l))] {
                let selected = self.data.as_ref().is_some_and(|d| d.source == source);
                if ui.selectable_label(selected, name).clicked() && !selected {
                    self.load(ui.ctx(), source);
                }
            }
        });
        if let Some(data) = &self.data {
            if matches!(data.source, Source::File(_)) {
                self.source_label(ui, l, &data.source);
            } else {
                ui.weak(format!("{} · OpenMM 300 K", l.tr(Msg::EnergySample)));
            }
        }
        ui.add_space(4.);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.browse(ui, Picker::Import);
            }
            ui.weak(l.tr(Msg::EnergyDrop));
        });
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            ui.monospace("window,step,cv,center,kappa");
            ui.label("U / kBT = ½ κ (CV − center)²");
            ui.label(l.tr(Msg::UmbrellaOneTemperatureAndOneStatic));
        });
    }

    fn parameters(&mut self, ui: &mut Ui, l: UiLang) {
        let Some(data) = &self.data else { return };
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(6.);
        let defaults = data.settings.clone();
        Self::grid(ui, l, &mut self.draft, data.meta.is_none());
        Self::subset(ui, l, &mut self.draft, &data.window_labels);
        Self::bootstrap(ui, l, &mut self.draft);
        Self::solver(ui, l, &mut self.draft);
        ui.add_space(8.);
        if ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong())
                    .fill(theme::accent_dim()),
            )
            .clicked()
        {
            self.analyze(ui.ctx());
        }
        if ui.button(l.tr(Msg::UmbrellaResetSettings)).clicked() {
            self.draft = defaults;
        }
    }

    fn grid(ui: &mut Ui, l: UiLang, s: &mut super::Settings, editable: bool) {
        ui.horizontal_wrapped(|ui| {
            let coord_id = ui.strong(l.tr(Msg::UmbrellaCoordinate)).id;
            ui.add_enabled_ui(editable, |ui| {
                let combo = egui::ComboBox::from_id_salt("cv-unit")
                    .selected_text(s.unit)
                    .width(90.)
                    .show_ui(ui, |ui| {
                        for unit in UNITS {
                            ui.selectable_value(&mut s.unit, unit, unit);
                        }
                    });
                combo.response.labelled_by(coord_id);
            });
        });
        let speed = (s.max - s.min).abs().clamp(1e-12, 1e9) * 0.002;
        number(
            ui,
            l.tr(Msg::UmbrellaLowerEdge),
            DragValue::new(&mut s.min).speed(speed).max_decimals(12),
        );
        number(
            ui,
            l.tr(Msg::UmbrellaUpperEdge),
            DragValue::new(&mut s.max).speed(speed).max_decimals(12),
        );
        number(
            ui,
            l.tr(Msg::Bins),
            DragValue::new(&mut s.bins).range(2..=16384),
        );
    }

    fn subset(ui: &mut Ui, l: UiLang, s: &mut super::Settings, labels: &[String]) {
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            ui.strong(l.tr(Msg::UmbrellaEquilibrationDiscard));
            ui.selectable_value(
                &mut s.discard_mode,
                DiscardMode::Rows,
                l.tr(Msg::UmbrellaRows),
            );
            ui.selectable_value(&mut s.discard_mode, DiscardMode::Percent, "%");
        });
        match s.discard_mode {
            DiscardMode::Rows => number(
                ui,
                l.tr(Msg::UmbrellaDiscardRows),
                DragValue::new(&mut s.discard_rows).range(0..=100_000),
            ),
            DiscardMode::Percent => number(
                ui,
                l.tr(Msg::UmbrellaDiscardPercent),
                DragValue::new(&mut s.discard_percent)
                    .range(0..=90)
                    .suffix("%"),
            ),
        }
        if !s.excluded.is_empty() {
            ui.horizontal_wrapped(|ui| {
                let excl = l.tr(Msg::UmbrellaExcludedWindows);
                ui.colored_label(theme::amber(), format!("{excl}: {}", s.excluded.len()));
                if ui.small_button(l.tr(Msg::UmbrellaRestoreAll)).clicked() {
                    s.excluded.clear();
                }
            });
            ui.horizontal_wrapped(|ui| {
                for label in labels {
                    if !s.excluded.contains(label) {
                        continue;
                    }
                    if ui.small_button(format!("+ {label}")).clicked() {
                        s.excluded.remove(label);
                    }
                }
            });
        }
    }

    fn bootstrap(ui: &mut Ui, l: UiLang, s: &mut super::Settings) {
        ui.add_space(5.);
        ui.checkbox(&mut s.bootstrap, l.tr(Msg::Umbrella95BlockBootstrap));
        if s.bootstrap {
            number(
                ui,
                l.tr(Msg::UmbrellaReplicates),
                DragValue::new(&mut s.draws).range(50..=1000),
            );
            number(
                ui,
                l.tr(Msg::UmbrellaSamplesPerBlock),
                DragValue::new(&mut s.block).range(1..=250000),
            );
            number(
                ui,
                l.tr(Msg::LabSeed),
                DragValue::new(&mut s.seed).range(0..=u32::MAX),
            );
            ui.weak(l.tr(Msg::UmbrellaUseAtLeastFourBlocks));
        }
    }

    fn solver(ui: &mut Ui, l: UiLang, s: &mut super::Settings) {
        ui.collapsing(l.tr(Msg::UmbrellaSolverSettings), |ui| {
            number(
                ui,
                l.tr(Msg::UmbrellaMaxIterations),
                DragValue::new(&mut s.iterations)
                    .range(1..=1_000_000)
                    .speed(100.),
            );
            let mut exp = (-s.tolerance.log10()).round() as i32;
            ui.horizontal_wrapped(|ui| {
                let id = ui.label(l.tr(Msg::UmbrellaTolerance)).id;
                ui.monospace("10^−");
                if ui
                    .add(DragValue::new(&mut exp).range(3..=14))
                    .labelled_by(id)
                    .changed()
                {
                    s.tolerance = 10_f64.powi(-exp);
                }
            });
        });
    }
    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| {
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.choose_source(ui, l);
            });
            ui.add_space(8.);
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.parameters(ui, l);
            });
            ui.add_space(8.);
            if ui
                .add_enabled(
                    self.current() && !self.busy(),
                    Button::new(l.tr(Msg::EnergyExport))
                        .min_size(egui::vec2(ui.available_width(), 32.)),
                )
                .clicked()
            {
                self.browse(ui, Picker::Export);
            }
            ui.weak(l.tr(Msg::UmbrellaIncludesTheInputCsvChecks));
        });
        if let Some(path) = &self.saved {
            ui.colored_label(theme::emerald(), path.display().to_string());
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }
}
