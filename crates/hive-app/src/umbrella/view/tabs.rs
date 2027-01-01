use super::*;
use crate::landscape::Action;
use crate::ui::glass;
use egui::{Button, RichText, Role};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tab {
    Wham,
    Landscape,
    Tools,
}

impl Panel {
    pub(super) fn show_surface(&mut self, ui: &mut Ui, l: UiLang) {
        match self.surface.show(ui, l) {
            None => return,
            Some(Action::Import) => self.tools.choose_trajectory(),
            Some(Action::Benchmark) => self.tools.choose_check(),
            Some(Action::Frames(target)) => self.tools.choose_frames_target(target),
        }
        self.tab = Tab::Tools;
        ui.ctx().request_repaint();
    }
    pub(super) fn tabs(&mut self, ui: &mut Ui, l: UiLang) {
        let busy = self.busy();
        ui.horizontal_wrapped(|ui| {
            let title = tr(
                l,
                "WHAM profiles",
                "WHAM 自由能曲线",
                "Profils WHAM",
                "WHAM-Profile",
                "Профілі WHAM",
            );
            let tools = tr(
                l,
                "Sampling & validation",
                "采样与验证",
                "Échantillonnage et validation",
                "Sampling und Validierung",
                "Вибірка та перевірка",
            );
            let landscape = tr(
                l,
                "2D landscape",
                "二维自由能图",
                "Paysage 2D",
                "2D-Landschaft",
                "2D-ландшафт",
            );
            let mut status_parts = Vec::new();
            for (tab, name) in [
                (Tab::Wham, title),
                (Tab::Landscape, landscape),
                (Tab::Tools, tools),
            ] {
                let selected = tab == self.tab;
                let resp = ui.add_enabled(
                    !busy,
                    Button::selectable(selected, RichText::new(name).strong())
                        .min_size(egui::vec2(120., 33.)),
                );
                glass::a11y_selected(&resp, Role::Tab, selected, name);
                if resp.clicked() {
                    self.tab = tab;
                }
            }
            if let Some(task) = &self.worker {
                status_parts.push(tr(
                    l,
                    "Calculating…",
                    "正在计算…",
                    "Calcul en cours…",
                    "Berechnung läuft…",
                    "Обчислення…",
                ));
                ui.spinner();
                if task.cancellable && ui.button(l.tr(Msg::LabStop)).clicked() {
                    task.cancel.store(true, Ordering::Relaxed);
                }
            }
            if self.tab == Tab::Wham && !self.current() && self.study.is_some() {
                let pending = l.tr(Msg::EnergyPending);
                status_parts.push(pending);
                ui.colored_label(theme::amber(), pending);
            }
            let status_msg = status_parts.join(" ");
            glass::a11y_live_status(ui, ui.make_persistent_id("umbrella-status"), &status_msg);
        });
        if let Some(e) = self.error.as_ref().filter(|_| self.tab != Tab::Landscape) {
            let resp = ui.colored_label(theme::rose(), e);
            glass::a11y_live_region(&resp, true, e);
        }
        ui.add_space(9.);
    }
}
