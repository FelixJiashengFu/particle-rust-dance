use super::*;
use crate::landscape::Action;
use crate::ui::i18n::Msg;
use egui::{Button, RichText};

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
            Some(Action::Frames) => self.tools.choose_frames(),
        }
        self.tab = Tab::Tools;
        ui.ctx().request_repaint();
    }
    pub(super) fn tabs(&mut self, ui: &mut Ui, l: UiLang) {
        let busy = self.busy();
        ui.horizontal_wrapped(|ui| {
            let title = l.tr(Msg::UmbrellaWhamProfiles);
            let tools = l.tr(Msg::UmbrellaSamplingValidation);
            let landscape = l.tr(Msg::Umbrella2dLandscape);
            for (tab, name) in [
                (Tab::Wham, title),
                (Tab::Landscape, landscape),
                (Tab::Tools, tools),
            ] {
                if ui
                    .add_enabled(
                        !busy,
                        Button::selectable(tab == self.tab, RichText::new(name).strong())
                            .min_size(egui::vec2(120., 33.)),
                    )
                    .clicked()
                {
                    self.tab = tab;
                }
            }
            if let Some(task) = &self.worker {
                ui.spinner();
                if task.cancellable && ui.button(l.tr(Msg::LabStop)).clicked() {
                    task.cancel.store(true, Ordering::Relaxed);
                }
            }
            if self.tab == Tab::Wham && !self.current() && self.study.is_some() {
                ui.colored_label(theme::amber(), l.tr(Msg::EnergyPending));
            }
        });
        if let Some(e) = self.error.as_ref().filter(|_| self.tab != Tab::Landscape) {
            ui.colored_label(theme::rose(), e);
        }
        ui.add_space(9.);
    }
}
