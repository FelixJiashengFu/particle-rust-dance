use super::command::{export, load_xyz_frame, read_run_dir};
use super::dynamics::{chair, Frame, MAX_STEPS};
use super::network::Model;
use super::plot::{show_plot, Observable};
use super::scene::{View, ORBIT_STEP};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    glass,
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::{accent, amber, labeled_compact_button},
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use egui::{RichText, Ui, Vec2};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DialogKey {
    Export,
    LoadXyz,
    LoadRun,
}

pub struct Panel {
    model: Model,
    pub(super) frames: Vec<Frame>,
    pub(super) cursor: usize,
    kelvin: f64,
    pub(super) playing: bool,
    pub(super) guard: bool,
    observable: Observable,
    export_to_cursor: bool,
    pub(super) view: View,
    dialogs: AsyncDialogRunner<DialogKey>,
    pub(super) notice: String,
    pub(super) notice_is_error: bool,
}

impl Panel {
    pub fn new() -> Self {
        let model = Model::load();
        let initial = Frame::start(&model, 300.).expect("validated bundled geometry");
        Self {
            model,
            frames: vec![initial],
            cursor: 0,
            kelvin: 300.,
            playing: true,
            guard: false,
            observable: Observable::MeanCc,
            export_to_cursor: false,
            view: View::default(),
            dialogs: AsyncDialogRunner::new(),
            notice: String::new(),
            notice_is_error: false,
        }
    }
    pub fn busy(&self) -> bool {
        self.dialogs.has_active()
    }
    fn can_step(&self) -> bool {
        self.cursor < MAX_STEPS && (!self.guard || self.cursor + 1 < self.frames.len())
    }
    fn restart(&mut self) {
        self.frames.clear();
        self.frames
            .push(Frame::start(&self.model, self.kelvin).expect("temperature slider is bounded"));
        self.cursor = 0;
        self.guard = false;
        self.notice.clear();
        self.notice_is_error = false;
    }
    pub(super) fn advance(&mut self) {
        if self.cursor + 1 < self.frames.len() {
            self.cursor += 1;
            return;
        }
        if self.cursor == MAX_STEPS {
            self.playing = false;
            return;
        }
        if let Some(f) = self.frames[self.cursor].next(&self.model) {
            self.frames.push(f);
            self.cursor += 1;
        } else {
            self.guard = true;
            self.playing = false;
        }
    }
    pub(super) fn step_backward(&mut self) {
        if self.cursor > 0 {
            self.playing = false;
            self.cursor -= 1;
        }
    }
    pub(super) fn step_forward(&mut self) {
        if self.can_step() {
            self.playing = false;
            self.advance();
        }
    }
    pub(super) fn handle_export(&mut self, parent_dir: &Path) {
        let mut dir = parent_dir.join("cyclohexane-deepmd");
        for i in 2..=1000 {
            if !dir.exists() {
                break;
            }
            dir = parent_dir.join(format!("cyclohexane-deepmd-{i}"));
        }
        let slice = if self.export_to_cursor {
            &self.frames[..=self.cursor]
        } else {
            &self.frames[..]
        };
        match export(&dir, slice) {
            Ok(()) => {
                let count = slice.len();
                let total = self.frames.len();
                self.notice_is_error = false;
                self.notice = if self.export_to_cursor && count < total {
                    format!(
                        "Exported {count}/{total} frames (up to cursor) → {}",
                        dir.display()
                    )
                } else {
                    format!("Exported {count} frames → {}", dir.display())
                };
            }
            Err(e) => {
                self.notice_is_error = true;
                self.notice = format!("{e:#}");
            }
        }
    }
    pub(super) fn handle_load_xyz(&mut self, path: &Path) {
        match load_xyz_frame(&self.model, path) {
            Ok(frame) => {
                self.frames = vec![frame];
                self.cursor = 0;
                self.playing = false;
                self.guard = false;
                self.notice_is_error = false;
                self.notice = format!("Loaded XYZ (1 frame) ← {}", path.display());
            }
            Err(e) => {
                self.notice_is_error = true;
                self.notice = format!("Load XYZ failed: {e:#}");
            }
        }
    }
    pub(super) fn handle_load_run(&mut self, dir: &Path) {
        match read_run_dir(&self.model, dir) {
            Ok(frames) => {
                let count = frames.len();
                self.frames = frames;
                self.cursor = 0;
                self.playing = false;
                self.guard = false;
                self.notice_is_error = false;
                self.notice = format!("Loaded run ({count} frames) ← {}", dir.display());
            }
            Err(e) => {
                self.notice_is_error = true;
                self.notice = format!("Load run failed: {e:#}");
            }
        }
    }
    fn controls(&mut self, ui: &mut Ui, lang: UiLang) {
        ui.horizontal_wrapped(|ui| {
            let can_step = self.can_step();
            let button = if self.playing {
                Msg::DeepmdStop
            } else {
                Msg::DeepmdStart
            };
            if ui
                .add_enabled(can_step, egui::Button::new(lang.tr(button)))
                .clicked()
            {
                self.playing = !self.playing;
            }
            if ui
                .add_enabled(can_step, egui::Button::new(lang.tr(Msg::DeepmdStep)))
                .clicked()
            {
                self.step_forward();
            }
            if ui.button(lang.tr(Msg::DeepmdReset)).clicked() {
                self.restart();
                self.playing = false;
            }
            ui.separator();
            if ui
                .add(
                    egui::Slider::new(&mut self.kelvin, 50.0..=450.0)
                        .step_by(10.)
                        .text(lang.tr(Msg::DeepmdLabel)),
                )
                .changed()
            {
                self.restart();
                self.playing = false;
            }
            ui.separator();
            ui.checkbox(&mut self.view.hydrogen, lang.tr(Msg::DeepmdHydrogen));
            ui.checkbox(&mut self.view.forces, lang.tr(Msg::DeepmdForces));
            if ui.button(lang.tr(Msg::DeepmdSide)).clicked() {
                self.view.yaw = 0.11;
                self.view.elevation = 0.18;
                self.view.zoom = 1.;
            }
            let step = Vec2::new(26., 24.);
            if labeled_compact_button(ui, "←", lang.tr(Msg::OrbitLeftLeft), step).clicked() {
                self.view.orbit_step(-ORBIT_STEP, 0.);
            }
            if labeled_compact_button(ui, "→", lang.tr(Msg::OrbitRightRight), step).clicked() {
                self.view.orbit_step(ORBIT_STEP, 0.);
            }
            if labeled_compact_button(ui, "↑", lang.tr(Msg::OrbitUpUp), step).clicked() {
                self.view.orbit_step(0., -ORBIT_STEP);
            }
            if labeled_compact_button(ui, "↓", lang.tr(Msg::OrbitDownDown), step).clicked() {
                self.view.orbit_step(0., ORBIT_STEP);
            }
            if labeled_compact_button(ui, "−", lang.tr(Msg::ZoomOut), step).clicked() {
                self.view.zoom_step(-1.);
            }
            if labeled_compact_button(ui, "+", lang.tr(Msg::ZoomInPlus), step).clicked() {
                self.view.zoom_step(1.);
            }
            ui.separator();
            if ui
                .add_enabled(!self.busy(), egui::Button::new(lang.tr(Msg::DeepmdLoadXyz)))
                .clicked()
            {
                self.playing = false;
                self.dialogs.open(
                    DialogKey::LoadXyz,
                    FileDialogSpec::pick_file().with_filter("XYZ", &["xyz"]),
                    ui.ctx(),
                );
            }
            if ui
                .add_enabled(!self.busy(), egui::Button::new(lang.tr(Msg::DeepmdLoadRun)))
                .clicked()
            {
                self.playing = false;
                self.dialogs
                    .open(DialogKey::LoadRun, FileDialogSpec::pick_folder(), ui.ctx());
            }
            if ui
                .add_enabled(!self.busy(), egui::Button::new(lang.tr(Msg::DeepmdExport)))
                .clicked()
            {
                self.playing = false;
                self.dialogs
                    .open(DialogKey::Export, FileDialogSpec::pick_folder(), ui.ctx());
            }
            ui.checkbox(&mut self.export_to_cursor, lang.tr(Msg::DeepmdExportCursor));
        });
    }
    fn body(&mut self, ui: &mut Ui, lang: UiLang, available: f32) {
        self.controls(ui, lang);
        ui.horizontal_wrapped(|ui| {
            ui.weak(lang.tr(Msg::DeepmdScope));
            if self.guard {
                let text = lang.tr(Msg::DeepmdWarning);
                glass::a11y_live_region(&ui.colored_label(amber(), text), true, text);
            }
            if self.cursor == MAX_STEPS {
                let text = lang.tr(Msg::DeepmdLimit);
                glass::a11y_live_region(&ui.strong(text), false, text);
            }
        });
        if !self.notice.is_empty() {
            glass::a11y_live_region(&ui.label(&self.notice), self.notice_is_error, &self.notice);
        }
        let f = &self.frames[self.cursor];
        let h = (available - 300.).max(180.);
        self.view.scene(ui, f, h, lang);
        ui.add_space(7.);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("{:.1} fs", f.time()))
                    .strong()
                    .size(20.)
                    .color(accent()),
            );
            ui.separator();
            ui.monospace(format!("T  {:.1} K", f.temperature()));
            ui.separator();
            ui.monospace(format!("{}  {:.4} Å", lang.tr(Msg::DeepmdCc), f.mean_cc()));
            ui.separator();
            ui.monospace(format!(
                "{}  {:+0.3} meV",
                lang.tr(Msg::DeepmdDelta),
                1000. * (f.total() - self.frames[0].total())
            ));
            ui.separator();
            ui.monospace(format!("{}  {:.3}", lang.tr(Msg::DeepmdChair), chair(&f.x)));
        });
        let plot_outcome = show_plot(
            ui,
            lang,
            &self.frames,
            &mut self.cursor,
            &mut self.observable,
        );
        if plot_outcome.seeked {
            self.playing = false;
        }
        let end = self.frames.len() - 1;
        ui.spacing_mut().slider_width = (ui.available_width() - 250.).max(80.);
        if ui
            .add_enabled(
                end > 0,
                egui::Slider::new(&mut self.cursor, 0..=end).text(lang.tr(Msg::DeepmdTimeline)),
            )
            .changed()
        {
            self.playing = false;
        }
    }

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        for result in self.dialogs.poll() {
            if let DialogResult::Selected { key, path } = result {
                match key {
                    DialogKey::Export => self.handle_export(&path),
                    DialogKey::LoadXyz => self.handle_load_xyz(&path),
                    DialogKey::LoadRun => self.handle_load_run(&path),
                }
            }
        }
        if !self.busy()
            && !egui::Popup::is_any_open(ui.ctx())
            && !ui.ctx().egui_wants_keyboard_input()
        {
            if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft)) {
                self.step_backward();
            }
            if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight)) {
                self.step_forward();
            }
        }
        let mut back = false;
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let title = lang.tr(Msg::DeepmdLab);
                back = show_workspace_header_with_focus(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title,
                        back_enabled: !self.busy(),
                        right_note: Some("DeepPot-SE   /   C₆H₁₂"),
                    },
                    focus.take_pending(),
                    |_| {},
                );
                ui.separator();
                let available = ui.available_height();
                egui::ScrollArea::vertical().show(ui, |ui| self.body(ui, *lang, available));
            });
        if self.playing && !self.busy() {
            self.advance();
            ui.ctx().request_repaint_after(Duration::from_millis(17));
        }
        let close = back
            || (!self.busy()
                && !egui::Popup::is_any_open(ui.ctx())
                && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)));
        if close {
            self.playing = false;
        }
        close
    }
}

#[cfg(test)]
impl Panel {
    pub(super) fn frames(&self) -> &[Frame] {
        &self.frames
    }
    pub(super) fn cursor(&self) -> usize {
        self.cursor
    }
    pub(super) fn set_cursor(&mut self, cursor: usize) {
        self.cursor = cursor.min(self.frames.len().saturating_sub(1));
    }
    pub(super) fn set_export_to_cursor(&mut self, enabled: bool) {
        self.export_to_cursor = enabled;
    }
    pub(super) fn notice(&self) -> &str {
        &self.notice
    }
    pub(super) fn notice_is_error(&self) -> bool {
        self.notice_is_error
    }
    pub(super) fn playing(&self) -> bool {
        self.playing
    }
    pub(super) fn set_observable(&mut self, observable: Observable) {
        self.observable = observable;
    }
}
