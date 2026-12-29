//! Form and command construction for two-dimensional free-energy workflows.
use super::{runner::source, Path, PathBuf, Picker, Task, Tools, Ui, UiLang};
use crate::ui::i18n::Msg;
use anyhow::{ensure, Context, Result};
use egui::DragValue;
use std::{fs::File, io::Write, process::Command};

const BUNDLED_PDB: &[u8] = include_bytes!("../../../../../tools/examples/landscape/rotors.pdb");
const BUNDLED_XTC: &[u8] = include_bytes!("../../../../../tools/examples/landscape/rotors.xtc");

#[derive(Clone)]
pub(super) struct Surface {
    pub pdb: String,
    pub trajectory: String,
    pub profile: Option<PathBuf>,
    bundled: bool,
    axes: [String; 2],
    interval: String,
    pbc: bool,
    start: u32,
    stop: Option<u32>,
    stride: u32,
    seed: u32,
    count: u32,
    threshold: f64,
    seeds: u32,
    bootstrap: u32,
    study_frames: u32,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            pdb: String::new(),
            trajectory: String::new(),
            profile: None,
            bundled: false,
            axes: ["1,2,3,4".into(), "2,3,4,5".into()],
            interval: String::new(),
            pbc: false,
            start: 0,
            stop: None,
            stride: 1,
            seed: 1729,
            count: 36000,
            threshold: 0.10,
            seeds: 20,
            bootstrap: 200,
            study_frames: 36000,
        }
    }
}

impl Task {
    pub(super) fn surface_title(self, l: UiLang) -> &'static str {
        match self {
            Self::Coverage => l.tr(Msg::Umbrella2dIntervalCoverage),
            Self::External => l.tr(Msg::Umbrella2dImportTrajectory),
            Self::Rotors => l.tr(Msg::Umbrella2dCoupledRotors),
            Self::SurfaceCheck => l.tr(Msg::Umbrella2dRotorBenchmark),
            Self::Frames => l.tr(Msg::Umbrella2dExportPdbPair),
            _ => unreachable!(),
        }
    }
}

impl Surface {
    pub(super) fn use_generated(&mut self, csv: &Path) {
        self.bundled = false;
        self.pdb = csv.with_file_name("rotors.pdb").display().to_string();
        self.trajectory = csv.with_file_name("rotors.xtc").display().to_string();
    }

    fn inputs(&self, cmd: &mut Command, dir: &Path) -> Result<()> {
        let (pdb, trajectory) = if self.bundled {
            let pdb = dir.join("rotors.pdb");
            let xtc = dir.join("rotors.xtc");
            File::create_new(&pdb)?.write_all(BUNDLED_PDB)?;
            File::create_new(&xtc)?.write_all(BUNDLED_XTC)?;
            (pdb, xtc)
        } else {
            (
                source(Path::new(&self.pdb))?,
                source(Path::new(&self.trajectory))?,
            )
        };
        cmd.arg("--topology")
            .arg(pdb)
            .arg("--trajectory")
            .arg(trajectory);
        Ok(())
    }

    fn profile(&self) -> Result<PathBuf> {
        source(
            self.profile
                .as_deref()
                .context("Run the 2D analysis first")?,
        )
    }

    pub(super) fn command(&self, task: Task, cmd: &mut Command, dir: &Path) -> Result<PathBuf> {
        match task {
            Task::Coverage => {
                let out = dir.join("coverage");
                cmd.args(["-m", "landscape_coverage", "--binary"])
                    .arg(std::env::current_exe()?)
                    .arg("--out")
                    .arg(&out)
                    .arg("--seeds")
                    .arg(self.seeds.to_string())
                    .arg("--frames")
                    .arg(self.study_frames.to_string())
                    .arg("--bootstrap")
                    .arg(self.bootstrap.to_string());
                Ok(out.join("coverage.json"))
            }
            Task::External => {
                let output = dir.join("coordinates.csv");
                // The bundled example consists of independent draws indexed by integer.
                let step = if self.bundled {
                    1.0
                } else {
                    self.interval
                        .trim()
                        .parse::<f64>()
                        .context("Enter the saved-frame interval in ps")?
                };
                ensure!(
                    step.is_finite() && step > 0.,
                    "Frame interval must be finite and positive"
                );
                cmd.args(["-m", "landscape_cv"]);
                self.inputs(cmd, dir)?;
                cmd.arg("--x")
                    .arg(self.axes[0].trim())
                    .arg("--y")
                    .arg(self.axes[1].trim())
                    .arg("--frame-ps")
                    .arg(step.to_string())
                    .arg("--start")
                    .arg(self.start.to_string())
                    .arg("--stride")
                    .arg(self.stride.to_string())
                    .arg("--output")
                    .arg(&output);
                if let Some(stop) = self.stop {
                    ensure!(stop > self.start, "End frame must follow start frame");
                    cmd.arg("--stop").arg(stop.to_string());
                }
                if self.pbc && !self.bundled {
                    cmd.arg("--pbc");
                }
                Ok(output)
            }
            Task::Rotors => {
                let out = dir.join("rotors");
                cmd.args(["-m", "landscape_demo", "generate", "--out"])
                    .arg(&out)
                    .arg("--seed")
                    .arg(self.seed.to_string())
                    .arg("--frames")
                    .arg(self.count.to_string());
                Ok(out.join("rotors.csv"))
            }
            Task::SurfaceCheck => {
                let output = dir.join("benchmark.json");
                cmd.args(["-m", "landscape_demo", "check", "--profile"])
                    .arg(self.profile()?)
                    .arg("--output")
                    .arg(&output)
                    .arg("--max-tv")
                    .arg(self.threshold.to_string());
                Ok(output)
            }
            Task::Frames => {
                let out = dir.join("representatives");
                cmd.args(["-m", "landscape_frames"]);
                let profile = self.profile()?;
                self.inputs(cmd, dir)?;
                cmd.arg("--profile").arg(profile).arg("--out").arg(&out);
                Ok(out.join("frames.json"))
            }
            _ => unreachable!(),
        }
    }

    fn external(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        ui.weak(l.tr(Msg::UmbrellaUse1BasedPdbAtom));
        for (label, axis) in ["X", "Y"].into_iter().zip(&mut self.axes) {
            ui.horizontal(|ui| {
                let id = ui.strong(label).id;
                ui.add(egui::TextEdit::singleline(axis).desired_width(205.))
                    .labelled_by(id);
            });
        }
        if self.bundled {
            ui.weak(l.tr(Msg::UmbrellaIndexOnlyNoPhysicalClock));
        } else {
            self.physical_settings(ui, l);
        }
        integer(
            ui,
            l.tr(Msg::UmbrellaFirstFrame0Based),
            &mut self.start,
            0,
            u32::MAX,
        );
        integer(ui, l.tr(Msg::UmbrellaStride), &mut self.stride, 1, u32::MAX);
        self.end_frame(ui, l);
        (self.bundled || !self.interval.is_empty())
            && self.axes.iter().all(|v| !v.trim().is_empty())
    }

    fn physical_settings(&mut self, ui: &mut Ui, l: UiLang) {
        ui.horizontal_wrapped(|ui| {
            let id = ui.label(l.tr(Msg::UmbrellaPsPerInputFrame)).id;
            ui.add(egui::TextEdit::singleline(&mut self.interval).desired_width(96.))
                .labelled_by(id);
        });
        ui.checkbox(
            &mut self.pbc,
            l.tr(Msg::UmbrellaPbcOrthorhombicMinimumImage),
        );
    }

    fn end_frame(&mut self, ui: &mut Ui, l: UiLang) {
        let mut limit = self.stop.is_some();
        ui.horizontal_wrapped(|ui| {
            let check = ui.checkbox(&mut limit, l.tr(Msg::UmbrellaStopBeforeFrame));
            if check.changed() {
                self.stop = limit.then_some(self.start.saturating_add(1000));
            }
            if let Some(end) = &mut self.stop {
                ui.add(DragValue::new(end).range(1..=u32::MAX))
                    .labelled_by(check.id);
            }
        });
    }
}

fn integer(ui: &mut Ui, label: &str, value: &mut u32, min: u32, max: u32) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(DragValue::new(value).range(min..=max))
            .labelled_by(id);
    });
}

impl Tools {
    pub(super) fn surface_form(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        let task = self.options.task;
        if matches!(task, Task::External | Task::Frames) {
            ui.checkbox(
                &mut self.options.surface.bundled,
                l.tr(Msg::UmbrellaUseBundledRotorPdbAnd),
            );
            if !self.options.surface.bundled {
                self.browse(ui, l, Picker::Pdb, "PDB");
                self.browse(ui, l, Picker::External, "XTC / TRR / DCD");
            }
        }
        let s = &mut self.options.surface;
        let files = s.bundled || (!s.pdb.is_empty() && !s.trajectory.is_empty());
        match task {
            Task::Coverage => {
                coverage(ui, l, s);
                true
            }
            Task::External => s.external(ui, l) && files,
            Task::Rotors => {
                ui.label(l.tr(Msg::UmbrellaIndependentDrawsFromASynthetic));
                integer(ui, l.tr(Msg::BundleSeed), &mut s.seed, 0, u32::MAX);
                integer(ui, l.tr(Msg::UmbrellaFrames), &mut s.count, 1000, 200000);
                ui.weak("PDB  +  XTC  +  CSV  +  JSON");
                true
            }
            Task::SurfaceCheck => {
                ui.label(l.tr(Msg::UmbrellaCompareTheCurrentRotorGrid));
                ui.horizontal(|ui| {
                    let id = ui.label("TV ≤").id;
                    ui.add(
                        DragValue::new(&mut s.threshold)
                            .speed(0.001)
                            .range(0.0..=1.),
                    )
                    .labelled_by(id);
                });
                current(ui, l, s)
            }
            Task::Frames => {
                ui.label(l.tr(Msg::UmbrellaUseTheOriginalFilesFor));
                ui.weak("A.pdb  +  B.pdb  +  frames.json");
                current(ui, l, s) && files
            }
            _ => unreachable!(),
        }
    }
}

fn coverage(ui: &mut Ui, l: UiLang, s: &mut Surface) {
    ui.label(l.tr(Msg::UmbrellaRunIndependentRotorEnsemblesCount));
    integer(
        ui,
        l.tr(Msg::UmbrellaIndependentSeeds),
        &mut s.seeds,
        1,
        100,
    );
    integer(
        ui,
        l.tr(Msg::UmbrellaFramesPerSeed),
        &mut s.study_frames,
        1000,
        200000,
    );
    integer(
        ui,
        l.tr(Msg::UmbrellaBootstrapReplicates),
        &mut s.bootstrap,
        50,
        1000,
    );
    ui.weak("coverage.json  +  seeds.csv  +  protocol.json");
}

fn current(ui: &mut Ui, l: UiLang, s: &Surface) -> bool {
    if s.profile.is_none() {
        ui.weak(l.tr(Msg::UmbrellaRunThe2dAnalysisWith));
        return false;
    }
    true
}

#[cfg(test)]
mod tests;
