//! Optional local Python integrations. The native analysis path never starts an interpreter.
mod form;
mod landscape;
mod results;
mod runner;

use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{Msg, UiLang},
    theme::{accent_dim, card_frame},
};
use egui::{Button, RichText, Ui};
use std::{
    path::{Path, PathBuf},
    sync::mpsc::TryRecvError,
    time::Duration,
};

pub(super) enum Event {
    Landscape(PathBuf),
    SurfaceCheck(PathBuf),
    OpenConformer(PathBuf),
    Csv(PathBuf),
    Thinned(PathBuf),
    Mbar(PathBuf),
    Benchmark(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Check,
    External,
    Rotors,
    SurfaceCheck,
    Frames,
    Coverage,
    Well,
    Pair,
    Plumed,
    Distance,
    Mbar,
    Thin,
    Benchmark,
    Study,
}

impl Task {
    const ALL: [Self; 13] = [
        Self::Well,
        Self::Pair,
        Self::Plumed,
        Self::Distance,
        Self::Mbar,
        Self::Thin,
        Self::Benchmark,
        Self::Study,
        Self::External,
        Self::Rotors,
        Self::SurfaceCheck,
        Self::Frames,
        Self::Coverage,
    ];
    fn title(self, l: UiLang) -> &'static str {
        match self {
            Self::External | Self::Rotors | Self::SurfaceCheck | Self::Frames | Self::Coverage => {
                self.surface_title(l)
            }
            Self::Check => l.tr(Msg::UmbrellaEnvironment),
            Self::Well => l.tr(Msg::UmbrellaOpenmmDoubleWell),
            Self::Pair => l.tr(Msg::UmbrellaOpenmmConfinedLjPair),
            Self::Plumed => l.tr(Msg::UmbrellaPlumedImportColvar),
            Self::Distance => l.tr(Msg::UmbrellaMdanalysisPairDistance),
            Self::Mbar => l.tr(Msg::UmbrellaPymbarReweight),
            Self::Thin => l.tr(Msg::UmbrellaPymbarThinWindows),
            Self::Benchmark => l.tr(Msg::UmbrellaAnalyticComparison),
            Self::Study => l.tr(Msg::UmbrellaValidationStudyFourRuns),
        }
    }
}

const CASES: [&str; 4] = ["well", "well-replica", "pair", "pair-half"];

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Picker {
    Python,
    Folder,
    Manifest,
    Trajectory,
    Saved,
    Pdb,
    External,
}

#[derive(Clone)]
struct Simulation {
    seed: u32,
    samples: u32,
    equil: u32,
    stride: u32,
    half: bool,
}

#[derive(Clone)]
struct Settings {
    surface: landscape::Surface,
    task: Task,
    python: String,
    folder: String,
    simulation: [Simulation; 2],
    manifest: String,
    trajectory: String,
    ids: [u64; 2],
    nm: String,
    ps: String,
    start: u64,
    stop: Option<u64>,
    iid: bool,
    rmse: Option<f64>,
    tv: Option<f64>,
    analytic_rmse: f64,
    barrier: f64,
    case: Option<&'static str>,
    reuse: bool,
    saved: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            surface: landscape::Surface::default(),
            task: Task::Well,
            python: std::env::var("HIVE_GUI_PYTHON").unwrap_or_default(),
            folder: String::new(),
            simulation: [
                Simulation {
                    seed: 1729,
                    samples: 2000,
                    equil: 2500,
                    stride: 100,
                    half: false,
                },
                Simulation {
                    seed: 4739,
                    samples: 1200,
                    equil: 5000,
                    stride: 250,
                    half: false,
                },
            ],
            manifest: String::new(),
            trajectory: String::new(),
            ids: [1, 2],
            nm: String::new(),
            ps: String::new(),
            start: 0,
            stop: None,
            iid: false,
            rmse: None,
            tv: None,
            analytic_rmse: 0.25,
            barrier: 0.4,
            case: None,
            reuse: false,
            saved: String::new(),
        }
    }
}

impl Settings {
    fn field(&mut self, key: Picker) -> &mut String {
        match key {
            Picker::Python => &mut self.python,
            Picker::Folder => &mut self.folder,
            Picker::Manifest => &mut self.manifest,
            Picker::Trajectory => &mut self.trajectory,
            Picker::Saved => &mut self.saved,
            Picker::Pdb => &mut self.surface.pdb,
            Picker::External => &mut self.surface.trajectory,
        }
    }
}

pub(super) struct Tools {
    options: Settings,
    dialogs: AsyncDialogRunner<Picker>,
    job: Option<runner::Job>,
    last: Option<runner::Outcome>,
    error: Option<String>,
    pending: Option<Event>,
}

impl Tools {
    pub(super) fn is_landscape(&self) -> bool {
        matches!(
            self.options.task,
            Task::External | Task::Rotors | Task::SurfaceCheck | Task::Frames | Task::Coverage
        )
    }

    pub(super) fn set_landscape(&mut self, profile: Option<&Path>) {
        self.options.surface.profile = profile.map(Path::to_path_buf);
    }

    pub(super) fn choose_trajectory(&mut self) {
        self.options.task = Task::External;
        self.error = None;
    }

    pub(super) fn choose_check(&mut self) {
        self.options.task = Task::SurfaceCheck;
        self.error = None;
    }

    #[cfg(test)]
    pub(super) fn choose_frames(&mut self) {
        self.choose_frames_target(crate::landscape::FrameTarget::Pair);
    }

    pub(super) fn choose_frames_target(&mut self, target: crate::landscape::FrameTarget) {
        self.options.surface.frame_target = target;
        self.options.task = Task::Frames;
        self.error = None;
    }

    #[cfg(test)]
    pub(super) fn choose_distance_with_stop_for_test(&mut self, stop: u64) {
        self.options.task = Task::Distance;
        self.options.stop = Some(stop);
    }

    #[cfg(test)]
    pub(super) fn choose_study_for_test(&mut self) {
        self.options.task = Task::Study;
    }

    pub(super) fn new() -> Self {
        Self {
            options: Settings::default(),
            dialogs: AsyncDialogRunner::new(),
            job: None,
            last: None,
            error: None,
            pending: None,
        }
    }

    pub(super) fn busy(&self) -> bool {
        self.job.is_some() || self.dialogs.has_active()
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context) -> Option<Event> {
        for dialog in self.dialogs.poll() {
            if let DialogResult::Selected { key, path } = dialog {
                if let Some(text) = path.to_str() {
                    *self.options.field(key) = text.to_owned();
                    self.error = None;
                } else {
                    self.error = Some("Select a UTF-8 path".into());
                }
            }
        }
        if let Some(job) = &self.job {
            match job.rx.try_recv() {
                Ok(Ok(mut outcome)) => {
                    if outcome.ok && outcome.task == Task::Rotors {
                        if let Some(path) = &outcome.path {
                            self.options.surface.use_generated(path);
                        }
                    }
                    self.pending = outcome.event.take();
                    self.last = Some(outcome);
                }
                Ok(Err(error)) => self.error = Some(format!("{error:#}")),
                Err(TryRecvError::Disconnected) => self.error = Some("Worker interrupted".into()),
                Err(TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(250));
                    return None;
                }
            }
            self.job = None;
        }
        self.pending.take()
    }

    fn browse(&mut self, ui: &mut Ui, l: UiLang, key: Picker, title: &str) {
        let label = ui.strong(title).id;
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 118.0).max(88.);
            ui.add(egui::TextEdit::singleline(self.options.field(key)).desired_width(width))
                .labelled_by(label);
            if ui.button(l.tr(Msg::UmbrellaBrowse)).clicked() {
                let spec = match key {
                    Picker::Saved | Picker::Folder => FileDialogSpec::pick_folder(),
                    Picker::Python => FileDialogSpec::pick_file(),
                    Picker::Pdb => FileDialogSpec::pick_file().with_filter("PDB", &["pdb"]),
                    Picker::External => FileDialogSpec::pick_file()
                        .with_filter("XTC / TRR / DCD", &["xtc", "trr", "dcd"]),
                    Picker::Manifest => FileDialogSpec::pick_file().with_filter("JSON", &["json"]),
                    Picker::Trajectory => {
                        FileDialogSpec::pick_file().with_filter("XYZ", &["xyz", "gz"])
                    }
                };
                if !self.dialogs.open(key, spec, ui.ctx()) {
                    self.error = Some("Could not open file picker".into());
                }
            }
        });
    }

    fn environment(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        let mut check = false;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.browse(
                ui,
                l,
                Picker::Python,
                l.tr(Msg::UmbrellaTrustedPython312Executable),
            );
            ui.horizontal_wrapped(|ui| {
                check = ui
                    .add_enabled(
                        !self.options.python.is_empty(),
                        Button::new(l.tr(Msg::UmbrellaCheckEnvironment)),
                    )
                    .clicked();
                ui.weak(l.tr(Msg::UmbrellaInstalledModulesOnly));
            });
            ui.collapsing(l.tr(Msg::UmbrellaSetUpTheOptionalTools), |ui| {
                ui.label(l.tr(Msg::UmbrellaFromTheMatchingSourceFolder));
                let command = "python -m pip install \".[umbrella]\"";
                ui.monospace(command);
                if ui.small_button(l.tr(Msg::UmbrellaCopyCommand)).clicked() {
                    ui.ctx().copy_text(command.into());
                }
                ui.monospace(if cfg!(windows) {
                    ".venv\\Scripts\\python.exe"
                } else {
                    ".venv/bin/python"
                });
            });
            ui.add_space(6.);
            self.browse(
                ui,
                l,
                Picker::Folder,
                l.tr(Msg::UmbrellaOutputFolderNewSubfolderPer),
            );
        });
        check
    }

    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        lang: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) {
        let mut launch = None;
        ui.add_enabled_ui(!self.busy(), |ui| {
            let task = self.options.task;
            let wide = ui.available_width() >= 810.;
            if wide {
                ui.columns(2, |panes| {
                    if self.environment(&mut panes[0], lang) {
                        launch = Some(Task::Check);
                    }
                    if self.form(&mut panes[1], lang, input, profile, grid) {
                        launch = Some(self.options.task);
                    }
                });
            } else {
                if self.environment(ui, lang) {
                    launch = Some(Task::Check);
                }
                ui.add_space(8.);
                if self.form(ui, lang, input, profile, grid) {
                    launch = Some(self.options.task);
                }
            }
            if task != self.options.task {
                self.error = None;
            }
        });
        if let Some(task) = launch {
            let mut settings = self.options.clone();
            settings.task = task;
            self.last = None;
            self.error = None;
            match runner::Job::start(ui.ctx(), settings, input, profile, grid) {
                Ok(job) => self.job = Some(job),
                Err(error) => self.error = Some(error.to_string()),
            }
        }
        ui.add_space(8.);
        self.status(ui, lang);
    }
}

#[test]
fn all_tool_forms_render_without_starting_python() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut tools = Tools::new();
    tools.options.folder = "output".into();
    tools.options.python = "selected-interpreter".into();
    tools.options.reuse = true;
    for lang in UiLang::ALL {
        for task in Task::ALL {
            tools.options.task = task;
            for width in [400., 1060.] {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 900.),
                    )),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    tools.show(
                        ui,
                        lang,
                        Some(Path::new("active.csv")),
                        Some(Path::new("profile.json")),
                        (-2., 2., 80),
                    );
                });
                output.textures_delta.clear();
                assert!(!tools.busy());
                assert!(tools.error.is_none());
                assert!(!output.shapes.is_empty());
                assert!(output.platform_output.accesskit_update.is_some());
            }
        }
    }
}
