use super::*;
use crate::ui::glass;
use egui::{ComboBox, DragValue};

fn number(ui: &mut Ui, title: &str, value: DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let field = ui.add(value);
        field.labelled_by(ui.label(title).id);
    });
}

fn limit(ui: &mut Ui, label: &str, v: &mut Option<f64>, default: f64, max: f64) {
    ui.horizontal_wrapped(|ui| {
        let mut active = v.is_some();
        if ui.checkbox(&mut active, label).changed() {
            *v = active.then_some(default);
        }
        if let Some(value) = v {
            let resp = ui.add(
                DragValue::new(value)
                    .range(0.0..=max)
                    .speed(0.001)
                    .max_decimals(6),
            );
            glass::a11y_name(&resp, label);
        }
    });
}

impl Tools {
    pub(super) fn form(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) -> bool {
        card_frame(false)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let task_label = ui.strong(l.tr(Msg::UmbrellaResearchTask));
                let task = &mut self.options.task;
                let combo = ComboBox::from_id_salt("umbrella-task")
                    .height(380.)
                    .width(ui.available_width())
                    .selected_text(task.title(l))
                    .show_ui(ui, |ui| {
                        for item in Task::ALL {
                            ui.selectable_value(task, item, item.title(l));
                        }
                    });
                combo.response.labelled_by(task_label.id);
                ui.add_space(7.);
                let available = match self.options.task {
                    Task::Pair | Task::Well => {
                        self.openmm(ui, l);
                        true
                    }
                    Task::Plumed => self.plumed(ui, l),
                    Task::Distance => self.distance(ui, l),
                    Task::Mbar | Task::Thin | Task::Benchmark => {
                        self.analysis(ui, l, input, profile, grid)
                    }
                    Task::Study => self.study(ui, l),
                    Task::External
                    | Task::Rotors
                    | Task::SurfaceCheck
                    | Task::Frames
                    | Task::Coverage => self.surface_form(ui, l),
                    Task::Check => false,
                };
                ui.add_space(8.);
                let ready =
                    !self.options.python.is_empty() && !self.options.folder.is_empty() && available;
                let run = Button::new(RichText::new(l.tr(Msg::UmbrellaRunTool)).strong())
                    .min_size(egui::vec2(ui.available_width(), 34.))
                    .fill(accent_dim());
                ui.add_enabled(ready, run).clicked()
            })
            .inner
    }

    fn plumed(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        self.browse(
            ui,
            l,
            Picker::Manifest,
            l.tr(Msg::UmbrellaWindowManifestJson),
        );
        ui.weak(l.tr(Msg::UmbrellaStaticHarmonicBiasOnOne));
        ui.collapsing(l.tr(Msg::UmbrellaExampleManifest), |ui| {
            let sample = r#"{
  "cv": "d", "cv_unit": "nm",
  "time_unit": "ps", "dt": 0.002,
  "temperature_k": 300,
  "energy_unit": "kJ/mol",
  "bias": "restraint.bias",
  "discard": 50,
  "windows": [
    {"label":"w0","file":"A/COLVAR",
     "center":0.3,"kappa":1000},
    {"label":"w1","file":"B/COLVAR",
     "center":0.35,"kappa":1000}
  ]
}"#;
            if ui.button(l.tr(Msg::UmbrellaCopyJson)).clicked() {
                ui.ctx().copy_text(sample.into());
            }
            ui.monospace(sample);
        });
        !self.options.manifest.is_empty()
    }

    fn openmm(&mut self, ui: &mut Ui, l: UiLang) {
        let pair = self.options.task == Task::Pair;
        let s = &mut self.options.simulation[usize::from(pair)];
        if pair {
            ui.weak("13 × 0.34 … 1.06 nm    ·    κ = 250 kBT/nm²");
            ui.label(l.tr(Msg::UmbrellaTheRadialProfileRetainsThe));
        } else {
            ui.weak("13 × −1.2 … 1.2 nm    ·    κ = 24 kBT/nm²");
            ui.label("F(x) / kBT = 3 · ((x / nm)² − 1)²");
        }
        number(
            ui,
            l.tr(Msg::UmbrellaFirstSeed),
            DragValue::new(&mut s.seed).range(1..=2_147_483_622u32),
        );
        number(
            ui,
            l.tr(Msg::UmbrellaSamplesPerWindow),
            DragValue::new(&mut s.samples).range(2..=76_923),
        );
        number(
            ui,
            l.tr(Msg::UmbrellaEquilibrationSteps),
            DragValue::new(&mut s.equil).range(1..=1_073_741_823),
        );
        number(
            ui,
            l.tr(Msg::UmbrellaStepsPerSample),
            DragValue::new(&mut s.stride).range(1..=1_073_741_823),
        );
        if pair {
            ui.checkbox(&mut s.half, l.tr(Msg::Umbrella1FsDoubleBothStep));
        }
        let dt = if pair { 0.002 } else { 0.004 };
        let production = dt * f64::from(s.samples) * f64::from(s.stride);
        let fs = if s.half { 1. } else { dt * 1000. };
        ui.weak(format!(
            "300 K  ·  {fs:.0} fs  ·  {:.3} + {production:.3} ps",
            dt * f64::from(s.equil)
        ));
    }

    fn distance(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        self.browse(ui, l, Picker::Trajectory, "HIVE · XYZ / XYZ.gz");
        let s = &mut self.options;
        ui.horizontal_wrapped(|ui| {
            for (id, title) in s.ids.iter_mut().zip(["ID A", "ID B"]) {
                let label = ui.label(title).id;
                ui.add(DragValue::new(id).range(0..=i64::MAX as u64))
                    .labelled_by(label);
            }
        });
        for (field, title) in [(&mut s.nm, "nm / HIVE"), (&mut s.ps, "ps / HIVE")] {
            ui.horizontal(|ui| {
                let input = ui.add(egui::TextEdit::singleline(field).desired_width(105.));
                input.labelled_by(ui.label(title).id);
            });
        }
        number(
            ui,
            l.tr(Msg::UmbrellaFirstStep),
            DragValue::new(&mut s.start),
        );
        ui.horizontal_wrapped(|ui| {
            let mut stop = s.stop.is_some();
            let last_step_label = l.tr(Msg::UmbrellaLastStep);
            let cb = ui.checkbox(&mut stop, last_step_label);
            if cb.changed() {
                s.stop = stop.then_some(s.start.saturating_add(1000));
            }
            if let Some(end) = &mut s.stop {
                let resp = ui
                    .add(DragValue::new(end).range(s.start..=u64::MAX))
                    .labelled_by(cb.id);
                glass::a11y_name(&resp, last_step_label);
            }
        });
        ui.weak(l.tr(Msg::UmbrellaMinimumImageDistanceOnlyThis));
        !s.trajectory.is_empty() && !s.nm.is_empty() && !s.ps.is_empty()
    }

    fn analysis(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) -> bool {
        let Some(input) = input else {
            ui.label(l.tr(Msg::UmbrellaLoadOrGenerateAWindow));
            return false;
        };
        ui.weak(
            input
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .as_ref(),
        );
        ui.weak(format!("{} … {}    ·    N = {}", grid.0, grid.1, grid.2));
        let s = &mut self.options;
        if s.task == Task::Thin {
            ui.label(l.tr(Msg::UmbrellaKeepEveryCeilGTh));
            return true;
        }
        if s.task == Task::Benchmark {
            ui.label(l.tr(Msg::UmbrellaRequiresTheOriginalOpenmmCsv));
            number(
                ui,
                "RMSE / kBT ≤",
                DragValue::new(&mut s.analytic_rmse)
                    .speed(0.005)
                    .range(0.0..=f64::MAX),
            );
            number(
                ui,
                "|ΔF‡| / kBT ≤",
                DragValue::new(&mut s.barrier)
                    .speed(0.005)
                    .range(0.0..=f64::MAX),
            );
            return profile.is_some();
        }
        if profile.is_some() {
            ui.strong(l.tr(Msg::UmbrellaCompareAgainstCurrentWham));
            limit(ui, "RMSE / kBT ≤", &mut s.rmse, 0.05, f64::MAX);
            limit(ui, "TV ≤", &mut s.tv, 0.02, 1.);
        } else {
            ui.weak(l.tr(Msg::UmbrellaRunWhamWithTheCurrent));
            return false;
        }
        ui.checkbox(
            &mut s.iid,
            l.tr(Msg::UmbrellaAssumeIndependentSamplesForStandard),
        );
        true
    }

    fn study(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        ui.label(l.tr(Msg::UmbrellaTwoDoubleWellSeedsAnd));
        let s = &mut self.options;
        let all = l.tr(Msg::UmbrellaAllFourCases);
        let case_combo = ComboBox::from_id_salt("study-case")
            .selected_text(s.case.unwrap_or(all))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.case, None, all);
                for item in CASES {
                    ui.selectable_value(&mut s.case, Some(item), item);
                }
            });
        glass::a11y_name(&case_combo.response, l.tr(Msg::UmbrellaStudyCase));
        ui.checkbox(&mut s.reuse, l.tr(Msg::UmbrellaReanalyzeSavedWindows));
        if self.options.reuse {
            self.browse(ui, l, Picker::Saved, "CSV + JSON");
            return !self.options.saved.is_empty();
        }
        true
    }
}
