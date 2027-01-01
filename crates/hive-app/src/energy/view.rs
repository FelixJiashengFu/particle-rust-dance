use super::{analyze_for_ui, export, transport, AnalysisOutcome, Mode, Settings};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    glass,
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::*,
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use anyhow::Result;
use egui::{Align, Button, Layout, RichText, Ui};
use serde_json::Value;
use std::{
    path::PathBuf,
    sync::{mpsc, Arc},
    time::Duration,
};

mod messages;
mod plot;
mod results;
mod table;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Dialog {
    Load,
    Export,
}

enum Outcome {
    Study(Arc<Value>),
    TransportPreview(Arc<transport::Preview>),
    Saved(PathBuf),
}

#[derive(Default)]
struct ModeState {
    source: Option<PathBuf>,
    settings: Settings,
    applied: Settings,
    task: Option<mpsc::Receiver<Result<Outcome>>>,
    result: Option<Arc<Value>>,
    preview: Option<Arc<transport::Preview>>,
    error: Option<String>,
    saved: Option<PathBuf>,
    display: results::Display,
    initialized: bool,
}

pub struct Panel {
    mode: Mode,
    modes: [ModeState; 4],
    dialogs: AsyncDialogRunner<Dialog>,
    dialog_mode: Option<Mode>,
    editing: bool,
}

impl Panel {
    pub fn new(mode: Mode, path: Option<PathBuf>, ctx: &egui::Context) -> Self {
        let mut panel = Self {
            mode,
            modes: std::array::from_fn(|_| ModeState::default()),
            dialogs: AsyncDialogRunner::new(),
            dialog_mode: None,
            editing: false,
        };
        let state = panel.state_mut(mode);
        state.source = path;
        state.initialized = true;
        panel.run_mode(mode, ctx);
        panel
    }

    fn state(&self, mode: Mode) -> &ModeState {
        &self.modes[mode.index()]
    }

    fn state_mut(&mut self, mode: Mode) -> &mut ModeState {
        &mut self.modes[mode.index()]
    }

    fn active(&self) -> &ModeState {
        self.state(self.mode)
    }

    fn active_mut(&mut self) -> &mut ModeState {
        self.state_mut(self.mode)
    }

    pub fn busy(&self) -> bool {
        self.modes.iter().any(|m| m.task.is_some()) || self.dialogs.has_active()
    }

    fn active_busy(&self) -> bool {
        self.active().task.is_some() || self.dialogs.has_active()
    }

    fn spawn(
        &mut self,
        mode: Mode,
        ctx: &egui::Context,
        job: impl FnOnce() -> Result<Outcome> + Send + 'static,
    ) {
        let wake = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let state = self.state_mut(mode);
        state.error = None;
        state.saved = None;
        match std::thread::Builder::new()
            .name("energy-analysis".to_string())
            .spawn(move || {
                let _ = tx.send(job());
                wake.request_repaint();
            }) {
            Ok(_) => state.task = Some(rx),
            Err(err) => state.error = Some(err.to_string()),
        }
    }

    fn run_mode(&mut self, mode: Mode, ctx: &egui::Context) {
        let (path, settings) = {
            let state = self.state_mut(mode);
            state.result = None;
            state.preview = None;
            state.display = results::Display::default();
            (state.source.clone(), state.settings)
        };
        self.spawn(mode, ctx, move || {
            match analyze_for_ui(mode, path.as_deref(), settings, UiLang::En)? {
                AnalysisOutcome::Study(result) => Ok(Outcome::Study(Arc::new(result))),
                AnalysisOutcome::TransportPreview(preview) => {
                    Ok(Outcome::TransportPreview(Arc::new(preview)))
                }
            }
        });
    }

    fn run(&mut self, ctx: &egui::Context) {
        self.run_mode(self.mode, ctx);
    }

    fn load_mode(&mut self, mode: Mode, path: PathBuf, ctx: &egui::Context) {
        let state = self.state_mut(mode);
        state.settings.synthetic = false;
        state.source = Some(path);
        state.initialized = true;
        self.run_mode(mode, ctx);
    }

    fn load(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.load_mode(self.mode, path, ctx);
    }

    fn export_mode(&mut self, mode: Mode, folder: PathBuf, lang: UiLang, ctx: &egui::Context) {
        let Some(result) = self.state(mode).result.clone() else {
            return;
        };
        self.spawn(mode, ctx, move || {
            let path = export::export_new(&folder, mode, &result, lang)?;
            Ok(Outcome::Saved(path.join("index.html")))
        });
    }

    fn poll(&mut self, ctx: &egui::Context, lang: UiLang) {
        for mode in Mode::ALL {
            let received = self.state(mode).task.as_ref().map(|t| t.try_recv());
            if let Some(res) = received {
                match res {
                    Err(mpsc::TryRecvError::Empty) => continue,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.state_mut(mode).error = Some("Analysis interrupted".into());
                    }
                    Ok(Err(e)) => self.state_mut(mode).error = Some(format!("{e:#}")),
                    Ok(Ok(Outcome::Saved(path))) => self.state_mut(mode).saved = Some(path),
                    Ok(Ok(Outcome::Study(data))) => {
                        let state = self.state_mut(mode);
                        state.applied = state.settings;
                        state.display = results::Display::for_data(mode, &data);
                        state.preview = None;
                        state.result = Some(data);
                    }
                    Ok(Ok(Outcome::TransportPreview(preview))) => {
                        let state = self.state_mut(mode);
                        state.applied = state.settings;
                        state.display = results::Display::for_data(mode, &preview.data);
                        state.result = None;
                        state.preview = Some(preview);
                    }
                }
                self.state_mut(mode).task = None;
            }
        }
        let target_mode = self.dialog_mode.unwrap_or(self.mode);
        for result in self.dialogs.poll() {
            self.dialog_mode = None;
            match result {
                DialogResult::Selected {
                    key: Dialog::Load,
                    path,
                } => self.load_mode(target_mode, path, ctx),
                DialogResult::Selected {
                    key: Dialog::Export,
                    path,
                } => self.export_mode(target_mode, path, lang, ctx),
                DialogResult::Cancelled(_) => {}
            }
        }
        if !self.active_busy() {
            let files = ctx.input(|i| i.raw.dropped_files.clone());
            if !files.is_empty() {
                if let [file] = files.as_slice() {
                    self.load(file.path().to_path_buf(), ctx);
                } else {
                    self.active_mut().error = Some(lang.tr(Msg::EnergyDrop).to_owned());
                }
            }
        }
    }

    fn dialog(&mut self, ui: &Ui, key: Dialog) {
        let spec = match key {
            Dialog::Load => FileDialogSpec::pick_file().with_filter("CSV", &["csv"]),
            Dialog::Export => FileDialogSpec::pick_folder(),
        };
        if self.dialogs.open(key, spec, ui.ctx()) {
            self.dialog_mode = Some(self.mode);
        } else {
            self.active_mut().error = Some("Could not open file picker".to_owned());
        }
    }

    fn select_mode(&mut self, mode: Mode, ctx: &egui::Context) {
        self.mode = mode;
        if !self.state(mode).initialized {
            self.state_mut(mode).initialized = true;
            self.run_mode(mode, ctx);
        }
    }

    fn tabs(&mut self, ui: &mut Ui, lang: UiLang) {
        ui.horizontal_wrapped(|ui| {
            for mode in Mode::ALL {
                let active = self.mode == mode;
                let btn = Button::selectable(
                    active,
                    RichText::new(lang.tr(mode.title())).size(15.).strong(),
                )
                .min_size(egui::vec2(142., 35.))
                .corner_radius(8.);
                if ui.add(btn).clicked() && !active {
                    self.select_mode(mode, ui.ctx());
                }
            }
        });
    }

    fn source_controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(6.);
        let mode = self.mode;
        if let Some(path) = self.active().source.clone() {
            let response = ui.label(
                RichText::new(path.file_name().unwrap_or_default().to_string_lossy()).strong(),
            );
            crate::ui::glass::accessible_popover_text(ui, &response, &path.display().to_string());
            ui.checkbox(
                &mut self.active_mut().settings.synthetic,
                l.tr(Msg::EnergyMark),
            );
        } else {
            pill_badge(ui, l.tr(Msg::EnergySample), amber(), amber_dim());
        }
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.dialog(ui, Dialog::Load);
            }
            if ui.button(l.tr(Msg::EnergyExample)).clicked() {
                *self.state_mut(mode) = ModeState {
                    initialized: true,
                    ..ModeState::default()
                };
                self.run_mode(mode, ui.ctx());
            }
        });
        ui.weak(l.tr(Msg::EnergyDrop));
        ui.add_space(6.);
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            for key in mode.headers().split(',') {
                let optional = Some(key) == mode.optional();
                ui.monospace(if optional {
                    format!("{key}  ({})", l.tr(Msg::EnergyOptional))
                } else {
                    key.to_owned()
                });
            }
        });
    }

    fn parameters(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(5.);
        let mode = self.mode;
        let s = &mut self.active_mut().settings;
        let note = match mode {
            Mode::Hydrogen => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyStack),
                    egui::DragValue::new(&mut s.cells).range(1..=u32::MAX),
                );
                Msg::EnergyHInfo
            }
            Mode::Her => {
                ui.strong("ΔG = ΔE + ΔZPE − TΔS + ΔG(other)");
                Msg::EnergySiteInfo
            }
            Mode::Battery => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyLimit),
                    egui::DragValue::new(&mut s.eol_pct)
                        .speed(0.1)
                        .range(0.001..=99.999),
                );
                ui.checkbox(&mut s.project, l.tr(Msg::EnergyProject));
                Msg::EnergyCellInfo
            }
            Mode::Transport => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyFirst),
                    egui::DragValue::new(&mut s.start).speed(0.01),
                );
                parameter(
                    ui,
                    l.tr(Msg::EnergyLast),
                    egui::DragValue::new(&mut s.stop).speed(0.01),
                );
                Msg::EnergyIonInfo
            }
        };
        ui.add_space(5.);
        ui.label(RichText::new(l.tr(note)).size(13.).color(text_secondary()));
        ui.add_space(8.);
        if ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong()).fill(accent_dim()),
            )
            .clicked()
        {
            self.run(ui.ctx());
        }
    }

    fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        let enabled = !self.active_busy();
        ui.add_enabled_ui(enabled, |ui| {
            card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.source_controls(ui, l);
            });
            ui.add_space(9.);
            card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.parameters(ui, l);
            });
            ui.add_space(10.);
            let state = self.active();
            let ready =
                state.result.is_some() && state.settings == state.applied && !self.active_busy();
            let export = Button::new(l.tr(Msg::EnergyExport))
                .min_size(egui::vec2(ui.available_width(), 32.));
            if ui.add_enabled(ready, export).clicked() {
                self.dialog(ui, Dialog::Export);
            }
        });
        if let Some(path) = &self.active().saved {
            let saved_text = path.display().to_string();
            let resp = ui.label(RichText::new(&saved_text).color(emerald()));
            glass::a11y_live_region(&resp, false, &saved_text);
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(saved_text);
            }
        }
        if let Some(err) = &self.active().error {
            let resp = ui.colored_label(rose(), err);
            glass::a11y_live_region(&resp, true, err);
        }
    }

    fn transport_preview_pane(&mut self, ui: &mut Ui, l: UiLang, preview: &transport::Preview) {
        if let Some((start, stop)) = self
            .active_mut()
            .display
            .show_transport_preview(ui, l, preview)
        {
            let state = self.active_mut();
            state.settings.start = start;
            state.settings.stop = stop;
            self.run_mode(Mode::Transport, ui.ctx());
        }
    }

    fn body(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.dialogs.has_active(), |ui| self.tabs(ui, l));
        ui.add_space(12.);
        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            let width = (ui.available_width() * 0.25).clamp(264., 346.);
            ui.allocate_ui_with_layout(egui::vec2(width, h), Layout::top_down(Align::Min), |ui| {
                ui.set_width(width);
                egui::ScrollArea::vertical()
                    .id_salt("energy-controls")
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui, l));
            });
            ui.add_space(9.);
            ui.allocate_ui_with_layout(ui.available_size(), Layout::top_down(Align::Min), |ui| {
                ui.set_width(ui.available_width());
                let busy_msg = if self.active_busy() {
                    l.tr(Msg::Running)
                } else {
                    ""
                };
                glass::a11y_live_status(ui, ui.make_persistent_id("energy-busy-status"), busy_msg);
                if self.active_busy() {
                    ui.spinner();
                }
                let mode = self.mode;
                let pending = self.active().applied != self.active().settings
                    && (self.active().result.is_some() || self.active().preview.is_some());
                if pending {
                    let msg = l.tr(Msg::EnergyPending);
                    let resp = ui.colored_label(amber(), msg);
                    glass::a11y_live_region(&resp, false, msg);
                } else if let Some(result) = self.active().result.clone() {
                    self.active_mut().display.show(ui, l, mode, &result);
                } else if let Some(preview) = self.active().preview.clone() {
                    self.transport_preview_pane(ui, l, &preview);
                } else if self.active().error.is_some() {
                    ui.heading(l.tr(Msg::EnergyColumns));
                    ui.label(mode.headers().replace(',', ", "));
                }
            });
        });
    }

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        let ctx = ui.ctx().clone();
        self.poll(&ctx, *lang);
        let mut back = false;
        let text_active = self.editing || ctx.text_edit_focused();
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let title = lang.tr(Msg::EnergyLab);
                back = show_workspace_header_with_focus(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title,
                        back_enabled: !self.busy(),
                        right_note: None,
                    },
                    !self.busy() && focus.take_pending(),
                    |_| {},
                );
                ui.add_space(6.);
                ui.separator();
                ui.add_space(8.);
                self.body(ui, *lang);
            });
        self.editing = ctx.text_edit_focused();
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(80));
            return false;
        }
        back || (!self.editing
            && !text_active
            && !egui::Popup::is_any_open(&ctx)
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)))
    }
}

fn parameter(ui: &mut Ui, label: &str, control: egui::DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(control).labelled_by(id);
    });
}

#[cfg(test)]
mod tests;
