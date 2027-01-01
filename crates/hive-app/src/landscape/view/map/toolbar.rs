use super::{Map, Quantity, Settings, TraceMode, UiLang};
use crate::ui::i18n::Msg;
use egui::Ui;
use hive_analytics::landscape::Surface;

impl Map {
    pub(super) fn toolbar(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        s: &Surface,
        draft: &mut Settings,
        edit: bool,
    ) {
        let has_halves = s.half1_probability.is_some() && s.half2_probability.is_some();
        if self.mode == Quantity::SplitDiff && !has_halves {
            self.mode = Quantity::Energy;
            self.texture = None;
        }
        self.mode_row(ui, l, has_halves, draft, edit);
        self.overlay_row(ui, l);
    }

    fn mode_row(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        has_halves: bool,
        draft: &mut Settings,
        edit: bool,
    ) {
        ui.horizontal_wrapped(|ui| {
            for (mode, title, enabled) in [
                (Quantity::Energy, l.tr(Msg::UmbrellaFreeEnergy), true),
                (Quantity::Mass, l.tr(Msg::LandscapeProbability), true),
                (Quantity::Count, l.tr(Msg::LandscapeCount), true),
                (Quantity::Support, l.tr(Msg::LandscapeWeightEss), true),
                (
                    Quantity::SplitDiff,
                    l.tr(Msg::LandscapeHalfDiff),
                    has_halves,
                ),
            ] {
                ui.add_enabled_ui(enabled, |ui| {
                    if ui.selectable_value(&mut self.mode, mode, title).changed() {
                        self.texture = None;
                    }
                });
            }
            ui.separator();
            if !draft.compare {
                self.select = 0;
            }
            ui.selectable_value(&mut self.select, 0, l.tr(Msg::ToolInspect));
            ui.add_enabled_ui(edit && draft.compare, |ui| {
                let tag = l.tr(Msg::LandscapeDraw);
                ui.selectable_value(&mut self.select, 1, format!("{tag} A"));
                ui.selectable_value(&mut self.select, 2, format!("{tag} B"));
            });
        });
    }

    fn overlay_row(&mut self, ui: &mut Ui, l: UiLang) {
        ui.horizontal_wrapped(|ui| {
            if self.mode == Quantity::Energy {
                let cap_changed = ui
                    .checkbox(&mut self.use_f_max, l.tr(Msg::LandscapeCapFMax))
                    .changed();
                let mut val_changed = false;
                ui.add_enabled_ui(self.use_f_max, |ui| {
                    val_changed = ui
                        .add(
                            egui::DragValue::new(&mut self.f_max)
                                .speed(0.1)
                                .range(0.1..=100.0)
                                .suffix(" kBT"),
                        )
                        .changed();
                });
                if cap_changed || val_changed {
                    self.texture = None;
                    self.contours = None;
                }
            }
            if ui
                .checkbox(&mut self.show_contours, l.tr(Msg::LandscapeContours))
                .changed()
            {
                self.contours = None;
            }
            ui.separator();
            for (tm, lbl) in [
                (TraceMode::Marginals, l.tr(Msg::LandscapeMarginal)),
                (TraceMode::Slices, l.tr(Msg::LandscapeSlice)),
                (TraceMode::Both, l.tr(Msg::LandscapeBoth)),
            ] {
                ui.selectable_value(&mut self.trace_mode, tm, lbl);
            }
            if self.viewport.is_zoomed() && ui.small_button(l.tr(Msg::ZaoReset)).clicked() {
                self.viewport.reset();
            }
        });
    }
}
