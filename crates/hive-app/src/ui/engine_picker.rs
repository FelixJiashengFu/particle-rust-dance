//! Session-only controls. An engine is highlighted only after the handover succeeds.
use std::path::PathBuf;

use egui::{ComboBox, RichText, Ui};

use crate::app_state::StudioState;
use crate::studio::engines::{EngineChoice, AUTO_GRID, AUTO_SPARSE};
use crate::ui::file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, emerald, text_secondary};

#[derive(Debug, Clone, Default)]
pub(crate) struct EnginePanel {
    pub active: EngineChoice,
    pub provider: String,
    pub requested: Option<EngineChoice>,
    pub connecting: Option<EngineChoice>,
    pub python: Option<PathBuf>,
    pub open: bool,
    pub demo: bool,
    pub count: u32,
    pub error: Option<String>,
    pub target: Option<EngineChoice>,
}

pub(crate) fn label(engine: EngineChoice, lang: UiLang) -> &'static str {
    match engine {
        EngineChoice::Native => "Particle/Dance · wgpu",
        EngineChoice::Cuda => "Particle/Dance · CUDA",
        EngineChoice::Auto => lang.tr(Msg::EngineAuto),
        EngineChoice::Cpu => lang.tr(Msg::EngineGrid),
        EngineChoice::Sparse => lang.tr(Msg::EngineSparse),
        EngineChoice::Direct => lang.tr(Msg::EngineDirect),
        EngineChoice::Precision => lang.tr(Msg::EnginePrecision),
        EngineChoice::Yoshida => lang.tr(Msg::EngineYoshida),
        EngineChoice::Openmm
            if std::env::var("PARTICLE_DANCE_OPENMM_PLATFORM").as_deref() == Ok("CUDA") =>
        {
            "OpenMM · CUDA"
        }
        EngineChoice::Lammps
            if (engine.uses_wsl()
                && std::env::var("PARTICLE_DANCE_KOKKOS_MODE").as_deref() != Ok("cpu"))
                || (!engine.uses_wsl()
                    && std::env::var_os("PARTICLE_DANCE_KOKKOS_CUDA")
                        .is_some_and(|x| !x.is_empty())) =>
        {
            "LAMMPS · CUDA"
        }
        EngineChoice::Openmm => "OpenMM",
        EngineChoice::Lammps => "LAMMPS",
    }
}

fn hint(engine: EngineChoice, lang: UiLang) -> &'static str {
    lang.tr(match engine {
        EngineChoice::Native => Msg::EngineGpuHint,
        EngineChoice::Cuda => Msg::EngineCudaHint,
        EngineChoice::Auto => Msg::EngineAutoHint,
        EngineChoice::Cpu => Msg::EngineGridHint,
        EngineChoice::Sparse => Msg::EngineSparseHint,
        EngineChoice::Direct => Msg::EngineDirectHint,
        EngineChoice::Precision => Msg::EnginePrecisionHint,
        EngineChoice::Yoshida => Msg::EngineYoshidaHint,
        EngineChoice::Openmm | EngineChoice::Lammps => Msg::EngineExternalHint,
    })
}

fn active_label(picker: &EnginePanel, lang: UiLang) -> String {
    let name = label(picker.active, lang);
    let actual = match (picker.active, picker.provider.as_str()) {
        (EngineChoice::Auto, AUTO_SPARSE) => EngineChoice::Sparse,
        (EngineChoice::Auto, AUTO_GRID) => EngineChoice::Cpu,
        _ => return name.to_owned(),
    };
    let detail = label(actual, lang)
        .rsplit('·')
        .next()
        .unwrap_or_default()
        .trim();
    format!("{name} → {detail}")
}

pub(crate) fn show(ui: &mut Ui, state: &mut StudioState) {
    let lang = state.chrome.lang;
    let picker = &mut state.chrome.engine;
    let current = active_label(picker, lang);
    let locked = state.sim.is_replaying() || state.runtime.has_gpu_fault();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let title = ui.label(
            RichText::new(lang.tr(Msg::EngineTitle))
                .size(12.)
                .color(text_secondary()),
        );
        let width = (ui.available_width() - 34.0).max(80.);
        let combo = ui
            .add_enabled_ui(!locked, |ui| {
                ComboBox::from_id_salt("studio_engine")
                    .selected_text(RichText::new(&current).strong().size(13.0).color(accent()))
                    .truncate()
                    .width(width)
                    .height(390.0)
                    .show_ui(ui, |ui| {
                        ui.set_min_width(202.0);
                        for choice in EngineChoice::ALL {
                            if choice == EngineChoice::Native || choice == EngineChoice::Openmm {
                                if choice.external() {
                                    ui.separator();
                                }
                                let section = if choice.external() {
                                    Msg::EngineExternal
                                } else {
                                    Msg::EngineNative
                                };
                                ui.weak(lang.tr(section));
                            }
                            let issue = choice
                                .check(state.sim.effective_config(), picker.count)
                                .err();
                            let needs_setup = (choice.needs_python() && picker.python.is_none())
                                || issue.is_some();
                            let name = label(choice, lang);
                            let text = if needs_setup && choice.external() {
                                format!("{name}   ·   {}…", lang.tr(Msg::EngineSetupNeeded))
                            } else {
                                name.into()
                            };
                            let unavailable = !choice.external() && needs_setup;
                            let response = ui.add_enabled(
                                !unavailable,
                                egui::Button::selectable(choice == picker.active, text),
                            );
                            let help = if let Some(issue) = issue.filter(|_| unavailable) {
                                lang.tr(issue.0)
                            } else {
                                hint(choice, lang)
                            };
                            glass::accessible_popover_text(ui, &response, help);
                            if response.clicked() {
                                picker.error = None;
                                if needs_setup {
                                    picker.target = Some(choice);
                                    picker.open = true;
                                } else if choice != picker.active {
                                    picker.requested = Some(choice);
                                }
                                ui.close();
                            }
                        }
                    })
                    .response
                    .labelled_by(title.id)
            })
            .inner;
        glass::a11y_name(&combo, format!("{} · {current}", lang.tr(Msg::EngineTitle)));
        let help = if state.sim.is_replaying() {
            lang.tr(Msg::EngineReplay)
        } else {
            hint(picker.active, lang)
        };
        glass::accessible_popover_text(ui, &combo, help);
        let setup = ui.add_sized([26., 24.], egui::Button::new("…"));
        glass::a11y_name(&setup, lang.tr(Msg::EngineSetup));
        glass::accessible_popover_text(ui, &setup, lang.tr(Msg::EngineSetup));
        if setup.clicked() {
            picker.error = None;
            picker.target = None;
            picker.open = true;
        }
    });
    ui.add_space(5.0);
}

fn native_options(
    ui: &mut Ui,
    picker: &mut EnginePanel,
    lang: UiLang,
    locked: bool,
    cfg: &hive_core::SimulationConfig,
) {
    ui.strong(lang.tr(Msg::EngineNative));
    let native_count = EngineChoice::ALL
        .iter()
        .take_while(|choice| !choice.external())
        .count();
    for row in EngineChoice::ALL[..native_count].chunks(2) {
        ui.columns(row.len(), |columns| {
            for (ui, &choice) in columns.iter_mut().zip(row) {
                let issue = choice.check(cfg, picker.count).err();
                let enabled = !locked && issue.is_none();
                let button = egui::Button::new(label(choice, lang))
                    .selected(choice == picker.active)
                    .min_size(egui::vec2(ui.available_width(), 28.));
                let response = ui.add_enabled(enabled, button);
                if response.clicked() {
                    picker.requested = Some(choice);
                }
                let help = issue.map_or_else(|| hint(choice, lang), |reason| lang.tr(reason.0));
                glass::accessible_popover_text(ui, &response, help);
            }
        });
    }
    if EngineChoice::Cuda.check(cfg, picker.count).is_err() {
        ui.colored_label(amber(), lang.tr(Msg::EngineCudaLimit));
    } else {
        ui.weak(format!(
            "F8 · wgpu ↔ CUDA   {}",
            lang.tr(Msg::EngineCudaHint)
        ));
    }
    ui.label(
        RichText::new(lang.tr(Msg::EngineDirectHint))
            .small()
            .color(text_secondary()),
    );
}

fn python_picker(
    ui: &mut Ui,
    picker: &mut EnginePanel,
    lang: UiLang,
    dialogs: &mut AsyncDialogRunner<()>,
) {
    let wsl = EngineChoice::Lammps.uses_wsl();
    ui.label(lang.tr(if wsl {
        Msg::EngineWslHint
    } else {
        Msg::EnginePythonHint
    }));
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                !dialogs.has_active(),
                egui::Button::new(lang.tr(Msg::EnginePython)),
            )
            .clicked()
        {
            dialogs.open((), FileDialogSpec::pick_file(), ui.ctx());
        }
        if let Some(path) = &picker.python {
            let short = path
                .ancestors()
                .nth(3)
                .and_then(|p| path.strip_prefix(p).ok())
                .unwrap_or(path);
            let text = short.to_string_lossy();
            let resp = ui.label(RichText::new(text.as_ref()).small().color(text_secondary()));
            glass::accessible_popover_text(ui, &resp, &path.to_string_lossy());
        }
    });
    if picker.python.is_none() {
        let command = if wsl {
            "Install-Engines.cmd --cuda"
        } else if cfg!(windows) {
            "python -m pip install numpy openmm lammps"
        } else {
            "python -m pip install numpy openmm 'lammps[mpi]'"
        };
        ui.monospace(command);
    }
    if cfg!(windows)
        && !wsl
        && (picker.python.is_none() || picker.target == Some(EngineChoice::Lammps))
    {
        ui.hyperlink_to(
            "LAMMPS · Microsoft MPI (msmpisetup.exe)",
            "https://www.microsoft.com/en-us/download/details.aspx?id=105289",
        );
    }
}

fn external_options(ui: &mut Ui, picker: &mut EnginePanel, lang: UiLang, enabled: bool) {
    ui.columns(2, |columns| {
        for (ui, choice) in columns
            .iter_mut()
            .zip([EngineChoice::Openmm, EngineChoice::Lammps])
        {
            let text = format!("{} · {}", lang.tr(Msg::EngineChange), label(choice, lang));
            let button = egui::Button::new(text)
                .selected(picker.active == choice)
                .min_size(egui::vec2(ui.available_width(), 30.));
            let ready = !choice.needs_python() || picker.python.is_some();
            if ui.add_enabled(enabled && ready, button).clicked() {
                picker.requested = Some(choice);
            }
        }
    });
}

fn connecting(ctx: &egui::Context, picker: &mut EnginePanel, choice: EngineChoice, lang: UiLang) {
    let response = egui::Modal::new(egui::Id::unique("connecting_engine")).show(ctx, |ui| {
        ui.set_width(320.);
        ui.horizontal(|ui| {
            ui.spinner();
            ui.strong(label(choice, lang));
        });
        ui.label(lang.tr(Msg::EngineConnecting));
        if ui.button(lang.tr(Msg::LabStop)).clicked() {
            ui.close();
        }
    });
    if response.should_close() {
        picker.open = false;
        picker.target = None;
    }
}

pub(crate) fn settings(
    ctx: &egui::Context,
    state: &mut StudioState,
    dialogs: &mut AsyncDialogRunner<()>,
) {
    let lang = state.chrome.lang;
    let picker = &mut state.chrome.engine;
    for result in dialogs.poll() {
        if let DialogResult::Selected { path, .. } = result {
            picker.python = Some(path);
            picker.error = None;
        }
    }
    if !picker.open {
        return;
    }
    if let Some(choice) = picker.connecting {
        connecting(ctx, picker, choice, lang);
        return;
    }
    let current = picker.active;
    let locked = state.sim.is_replaying() || state.runtime.has_gpu_fault();
    let cfg = state.sim.effective_config();
    let issue = EngineChoice::Openmm.check(cfg, picker.count).err();
    let frame = egui::Frame::popup(&ctx.global_style())
        .inner_margin(16)
        .corner_radius(15);
    let response = egui::Modal::new(egui::Id::unique("engine_settings"))
        .frame(frame)
        .show(ctx, |ui| {
            ui.set_width((ctx.content_rect().width() - 80.).clamp(285., 465.));
            ui.spacing_mut().item_spacing.y = 8.;
            ui.horizontal(|ui| {
                ui.heading(lang.tr(Msg::EngineSetup));
                if let Some(choice) = picker.target.filter(|c| c.external()) {
                    ui.weak(format!(" / {}", label(choice, lang)));
                }
            });
            ui.label(
                RichText::new(format!("{}  ·  {}", label(current, lang), picker.provider))
                    .color(accent()),
            );
            if let Some(error) = &picker.error {
                ui.colored_label(ui.visuals().error_fg_color, lang.tr(Msg::EngineFailed));
                ui.label(RichText::new(error).small());
            }
            if locked {
                ui.weak(lang.tr(Msg::EngineReplay));
            }
            egui::ScrollArea::vertical()
                .max_height((ctx.content_rect().height() - 195.).max(145.))
                .show(ui, |ui| {
                    native_options(ui, picker, lang, locked, cfg);
                    ui.separator();
                    ui.strong(lang.tr(Msg::EngineExternal));
                    ui.label(lang.tr(Msg::EngineExternalHint));
                    if let Some(problem) = &issue {
                        ui.colored_label(amber(), lang.tr(problem.0));
                    } else {
                        ui.colored_label(emerald(), lang.tr(Msg::EngineReady));
                    }
                    ui.horizontal_wrapped(|ui| {
                        let enabled = !state.yaml.is_dirty() && !state.runtime.is_recording();
                        if ui
                            .add_enabled(enabled, egui::Button::new(lang.tr(Msg::EngineDemo)))
                            .clicked()
                        {
                            picker.demo = true;
                            picker.error = None;
                        }
                    });
                    ui.weak(lang.tr(if state.yaml.is_dirty() {
                        Msg::EngineDirty
                    } else if state.runtime.is_recording() {
                        Msg::EngineDemoLock
                    } else {
                        Msg::EngineDemoHint
                    }));
                    python_picker(ui, picker, lang, dialogs);
                    let enabled = issue.is_none() && !locked && !dialogs.has_active();
                    external_options(ui, picker, lang, enabled);
                });
            ui.separator();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(lang.tr(Msg::EngineClose)).clicked() {
                    ui.close();
                }
            });
        });
    if response.should_close() {
        picker.open = false;
        picker.target = None;
    }
}

#[cfg(test)]
mod tests;
