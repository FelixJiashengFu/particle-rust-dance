use super::{theme, Action, Page, Picker, Settings, UiLang};
use crate::ui::i18n::Msg;
use egui::{Button, DragValue, RichText, Ui};
use hive_analytics::landscape::{Axis, Region};

fn axis(ui: &mut Ui, l: UiLang, key: &str, a: &mut Axis, locked: bool) {
    let speed = (a.max - a.min).abs().clamp(1e-9, 1e9) / 500.;
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(key);
            let bins = ui.label(l.tr(Msg::Bins)).id;
            ui.add(DragValue::new(&mut a.bins).range(2..=512))
                .labelled_by(bins);
            ui.add_enabled_ui(!locked, |ui| {
                ui.checkbox(&mut a.periodic, l.tr(Msg::LandscapePeriodic));
            });
        });
        ui.horizontal_wrapped(|ui| {
            let lo = ui.label("Min").id;
            ui.add(DragValue::new(&mut a.min).speed(speed).max_decimals(10))
                .labelled_by(lo);
            let hi = ui.label("Max").id;
            ui.add(DragValue::new(&mut a.max).speed(speed).max_decimals(10))
                .labelled_by(hi);
        });
    });
}

fn interval(ui: &mut Ui, key: &str, lo: &mut usize, hi: &mut usize, n: usize) {
    let label = ui.label(key).id;
    ui.add(DragValue::new(lo).range(0..=n - 1))
        .labelled_by(label);
    let to = ui.label("→").id;
    ui.add(DragValue::new(hi).range(0..=n - 1)).labelled_by(to);
}

fn region(ui: &mut Ui, key: &str, r: &mut Region, nx: usize, ny: usize) {
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                if key == "A" {
                    theme::accent()
                } else {
                    theme::amber()
                },
                RichText::new(key).strong(),
            );
            interval(ui, "X", &mut r.x_start, &mut r.x_end, nx);
            interval(ui, "Y", &mut r.y_start, &mut r.y_end, ny);
        })
    });
}

fn sampling(ui: &mut Ui, l: UiLang, s: &mut Settings, n: usize, locked: bool) {
    ui.collapsing(l.tr(Msg::LandscapeGridSampleRange), |ui| {
        axis(ui, l, "X", &mut s.x, locked);
        axis(ui, l, "Y", &mut s.y, locked);
        ui.horizontal_wrapped(|ui| {
            interval(
                ui,
                l.tr(Msg::LandscapeRows0Based),
                &mut s.first,
                &mut s.last,
                n,
            );
        });
    });
    ui.add_space(4.);
    ui.checkbox(&mut s.compare, l.tr(Msg::LandscapeCompareRegionsAAndB));
    if !s.compare {
        s.use_blocks = false;
        return;
    }
    ui.weak(l.tr(Msg::LandscapeBinIndicesFrom0Reverse));
    region(ui, "A", &mut s.a, s.x.bins, s.y.bins);
    region(ui, "B", &mut s.b, s.x.bins, s.y.bins);
    bootstrap(ui, l, s);
}

fn bootstrap(ui: &mut Ui, l: UiLang, s: &mut Settings) {
    ui.add_space(4.);
    ui.checkbox(&mut s.use_blocks, l.tr(Msg::Landscape95IntervalForDeltaF));
    if s.use_blocks {
        ui.horizontal_wrapped(|ui| {
            let id = ui.label(l.tr(Msg::LandscapeDraws)).id;
            ui.add(DragValue::new(&mut s.bootstrap.replicates).range(50..=1000))
                .labelled_by(id);
            let block = ui.label(l.tr(Msg::LandscapeBlockLength)).id;
            ui.add(DragValue::new(&mut s.bootstrap.block_size).range(1..=250000))
                .labelled_by(block);
            let seed = ui.label(l.tr(Msg::BundleSeed)).id;
            ui.add(DragValue::new(&mut s.bootstrap.seed).range(0..=u32::MAX))
                .labelled_by(seed);
        });
    }
}

impl Page {
    fn data_controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            let demo = l.tr(Msg::LandscapeCoupledRotors);
            if ui
                .selectable_label(self.source.as_ref().is_some_and(|s| s.example), demo)
                .clicked()
            {
                self.load(ui.ctx(), None);
            }
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.open(ui.ctx(), Picker::Csv);
            }
        });
        if let Some(d) = &self.source {
            let source = if d.metadata["time_kind"] == "index" {
                l.tr(Msg::LandscapeIndependentDrawsNoPhysicalClock)
            } else {
                d.metadata["source"].as_str().unwrap_or("CSV")
            };
            ui.weak(source);
            for key in ["x", "y"] {
                let a = &d.metadata[key];
                let raw = a["label"].as_str().unwrap_or(key);
                let label = if l == UiLang::Zh {
                    raw.replacen("Dihedral ", "二面角 ", 1)
                        .replacen("Angle ", "键角 ", 1)
                        .replacen("Distance ", "距离 ", 1)
                } else {
                    raw.to_string()
                };
                ui.label(format!(
                    "{}   {}  /  {}",
                    key.to_uppercase(),
                    label,
                    a["unit"].as_str().unwrap_or("1")
                ));
            }
        }
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            ui.monospace("frame,time_ps,x,y,weight");
            ui.label(l.tr(Msg::LandscapeEquilibriumFramesOnlyUse1));
        });
        if ui
            .button(l.tr(Msg::LandscapeExtractFromTrajectory))
            .clicked()
        {
            self.next = Some(Action::Import);
        }
    }

    fn settings(&mut self, ui: &mut Ui, l: UiLang) {
        let (Some(data), Some(s)) = (&self.source, &mut self.draft) else {
            return;
        };
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(5.);
        let initial = Settings::initial(data);
        sampling(ui, l, s, data.observations.len(), data.sidecar.is_some());
        ui.add_space(7.);
        let run = ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong())
                    .fill(theme::accent_dim()),
            )
            .clicked();
        if ui
            .small_button(l.tr(Msg::LandscapeRestoreFullGrid))
            .clicked()
        {
            *s = initial;
        }
        if run {
            self.analyze(ui.ctx());
        }
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| {
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.data_controls(ui, l);
            });
            ui.add_space(8.);
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.settings(ui, l);
            });
            ui.add_space(8.);
            let valid = self.profile().is_some();
            if ui
                .add_enabled(
                    valid,
                    Button::new(l.tr(Msg::EnergyExport))
                        .min_size(egui::vec2(ui.available_width(), 32.)),
                )
                .clicked()
            {
                self.open(ui.ctx(), Picker::Folder);
            }
            ui.add_space(5.);
            let available = self.active.as_ref().is_some_and(|a| {
                a.study
                    .regions
                    .as_ref()
                    .is_some_and(|r| r.frames.a.is_some() && r.frames.b.is_some())
                    && a.study.data.metadata["trajectory_sha256"].is_string()
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        valid && available,
                        Button::new(l.tr(Msg::LandscapeExportABPdb)),
                    )
                    .clicked()
                {
                    self.next = Some(Action::Frames);
                }
                if ui
                    .add_enabled(valid, Button::new(l.tr(Msg::LandscapeCheckRotors)))
                    .clicked()
                {
                    self.next = Some(Action::Benchmark);
                }
            });
        });
        if let Some(path) = &self.saved {
            ui.colored_label(theme::emerald(), path.display().to_string());
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }
}
