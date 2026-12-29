use super::{tr, Map, Quantity, Settings, TraceMode, UiLang};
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
                (
                    Quantity::Energy,
                    tr(
                        l,
                        "Free energy",
                        "自由能",
                        "Énergie libre",
                        "Freie Energie",
                        "Вільна енергія",
                    ),
                    true,
                ),
                (
                    Quantity::Mass,
                    tr(
                        l,
                        "Probability",
                        "概率",
                        "Probabilité",
                        "Wahrscheinlichkeit",
                        "Імовірність",
                    ),
                    true,
                ),
                (
                    Quantity::Count,
                    tr(l, "Count", "计数", "Nombre", "Anzahl", "Кількість"),
                    true,
                ),
                (
                    Quantity::Support,
                    tr(
                        l,
                        "Weight ESS",
                        "权重 ESS",
                        "ESS pondéré",
                        "Gewichtete ESS",
                        "Зважена ESS",
                    ),
                    true,
                ),
                (
                    Quantity::SplitDiff,
                    tr(
                        l,
                        "Half diff",
                        "前后半差",
                        "Écart moitiés",
                        "Hälftendiff.",
                        "Різн. половин",
                    ),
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
            ui.selectable_value(
                &mut self.select,
                0,
                tr(l, "Inspect", "查看", "Examiner", "Prüfen", "Огляд"),
            );
            ui.add_enabled_ui(edit && draft.compare, |ui| {
                let tag = tr(l, "Draw", "框选", "Tracer", "Markieren", "Вибрати");
                ui.selectable_value(&mut self.select, 1, format!("{tag} A"));
                ui.selectable_value(&mut self.select, 2, format!("{tag} B"));
            });
        });
    }

    fn overlay_row(&mut self, ui: &mut Ui, l: UiLang) {
        ui.horizontal_wrapped(|ui| {
            if self.mode == Quantity::Energy {
                let cap_changed = ui
                    .checkbox(
                        &mut self.use_f_max,
                        tr(
                            l,
                            "Cap F_max",
                            "上限 F_max",
                            "Plafond F_max",
                            "Limit F_max",
                            "Межа F_max",
                        ),
                    )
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
                .checkbox(
                    &mut self.show_contours,
                    tr(l, "Contours", "等值线", "Contours", "Konturen", "Ізолінії"),
                )
                .changed()
            {
                self.contours = None;
            }
            ui.separator();
            for (tm, lbl) in [
                (
                    TraceMode::Marginals,
                    tr(l, "Marginal", "边际", "Marginale", "Rand", "Маргіналі"),
                ),
                (
                    TraceMode::Slices,
                    tr(
                        l,
                        "1D slice",
                        "一维切片",
                        "Coupe 1D",
                        "1D-Schnitt",
                        "1D-зріз",
                    ),
                ),
                (
                    TraceMode::Both,
                    tr(l, "Both", "叠加", "Les deux", "Beide", "Обидва"),
                ),
            ] {
                ui.selectable_value(&mut self.trace_mode, tm, lbl);
            }
            if self.viewport.is_zoomed()
                && ui
                    .small_button(tr(
                        l,
                        "Reset view",
                        "重置视图",
                        "Réinit. vue",
                        "Ansicht zurück",
                        "Скинути вид",
                    ))
                    .clicked()
            {
                self.viewport.reset();
            }
        });
    }
}
