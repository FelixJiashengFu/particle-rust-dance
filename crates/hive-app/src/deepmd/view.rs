use super::command::export;
use super::dynamics::{Frame, MAX_STEPS};
use super::network::Model;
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
use egui::{Align2, FontId, Pos2, RichText, Role, Sense, Stroke, Ui, Vec2};
use std::time::Duration;

pub struct Panel {
    model: Model,
    pub(super) frames: Vec<Frame>,
    pub(super) cursor: usize,
    kelvin: f64,
    pub(super) playing: bool,
    pub(super) guard: bool,
    pub(super) view: View,
    dialogs: AsyncDialogRunner<()>,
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
            view: View::default(),
            dialogs: AsyncDialogRunner::new(),
            notice: String::new(),
            notice_is_error: false,
        }
    }
    pub fn busy(&self) -> bool {
        self.dialogs.has_active()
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
    fn advance(&mut self) {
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
    fn controls(&mut self, ui: &mut Ui, lang: UiLang) {
        ui.horizontal_wrapped(|ui| {
            let can_step =
                self.cursor < MAX_STEPS && (!self.guard || self.cursor + 1 < self.frames.len());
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
                self.playing = false;
                self.advance();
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
            if ui
                .add_enabled(!self.busy(), egui::Button::new(lang.tr(Msg::DeepmdExport)))
                .clicked()
            {
                self.playing = false;
                self.dialogs
                    .open((), FileDialogSpec::pick_folder(), ui.ctx());
            }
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
        let h = (available - 260.).max(180.);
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
        });
        let end = self.frames.len() - 1;
        self.mean_cc_plot(ui, f, lang, end);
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

    fn mean_cc_plot(&self, ui: &mut Ui, f: &Frame, lang: UiLang, end: usize) {
        let (space, plot_resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 90.), Sense::hover());
        glass::a11y_label(
            &plot_resp,
            Role::Canvas,
            format!(
                "{} ({:.4} Å, {:.1} fs)",
                lang.tr(Msg::DeepmdCc),
                f.mean_cc(),
                f.time()
            ),
        );
        let painter = ui.painter_at(space);
        let mut rect = space;
        rect.max.x -= 40.;
        rect.max.y -= 16.;
        let y = |a: f64| rect.bottom() - rect.height() * ((a - 1.44) / 0.18) as f32;
        let x = |i: usize| rect.left() + rect.width() * (i as f32 / end.max(100) as f32);
        for level in [1.46, 1.53, 1.60] {
            painter.hline(
                rect.x_range(),
                y(level),
                Stroke::new(1., ui.visuals().weak_text_color().gamma_multiply(0.3)),
            );
            painter.text(
                Pos2::new(space.right() - 4., y(level)),
                Align2::RIGHT_CENTER,
                format!("{level:.2}"),
                FontId::monospace(11.),
                ui.visuals().text_color(),
            );
        }
        for (t, pos, align) in [
            (0., rect.left(), Align2::LEFT_BOTTOM),
            (
                end.max(100) as f32 / 4.,
                rect.center().x,
                Align2::CENTER_BOTTOM,
            ),
            (end.max(100) as f32 / 2., rect.right(), Align2::RIGHT_BOTTOM),
        ] {
            painter.text(
                Pos2::new(pos, space.bottom()),
                align,
                format!("{t} fs"),
                FontId::monospace(11.),
                ui.visuals().text_color(),
            );
        }
        if end > 0 {
            let points = self
                .frames
                .iter()
                .map(|p| Pos2::new(x(p.step), y(p.mean_cc())))
                .collect();
            painter.add(egui::Shape::line(points, Stroke::new(1.6, accent())));
        }
        painter.circle_filled(Pos2::new(x(f.step), y(f.mean_cc())), 4., amber());
    }

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        for result in self.dialogs.poll() {
            if let DialogResult::Selected { path, .. } = result {
                let mut dir = path.join("cyclohexane-deepmd");
                for i in 2..=1000 {
                    if !dir.exists() {
                        break;
                    }
                    dir = path.join(format!("cyclohexane-deepmd-{i}"));
                }
                match export(&dir, &self.frames[..=self.cursor]) {
                    Ok(()) => {
                        self.notice = dir.display().to_string();
                        self.notice_is_error = false;
                    }
                    Err(e) => {
                        self.notice = format!("{e:#}");
                        self.notice_is_error = true;
                    }
                }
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
