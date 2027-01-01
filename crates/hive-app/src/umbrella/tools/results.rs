use super::*;
use crate::ui::theme::{amber, emerald, rose};
use serde_json::Value;

fn path_row(ui: &mut Ui, l: UiLang, path: &Path) {
    ui.horizontal_wrapped(|ui| {
        if ui.small_button(l.tr(Msg::EnergyCopypath)).clicked() {
            ui.ctx().copy_text(path.display().to_string());
        }
        ui.label(path.display().to_string());
    });
}

fn number(value: &Value) -> String {
    value
        .as_f64()
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.5}"))
}

fn study(ui: &mut Ui, l: UiLang, data: &Value, path: &Path) -> Option<Event> {
    let dir = path.parent()?;
    let mut event = None;
    for row in data["cases"].as_array()? {
        let Some(case) = row["case"].as_str().filter(|c| CASES.contains(c)) else {
            continue;
        };
        ui.push_id(case, |ui| {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong(case);
                if row["passed"] == true {
                    ui.colored_label(emerald(), l.tr(Msg::UmbrellaPassed));
                } else {
                    ui.colored_label(rose(), l.tr(Msg::UmbrellaFailed));
                }
                if ui.small_button(l.tr(Msg::UmbrellaLoadCsv)).clicked() {
                    event = Some(Event::Csv(dir.join(format!("{case}.csv"))));
                    ui.ctx().request_repaint();
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(format!(
                    "WHAM ↔ MBAR  ·  RMSE {} kBT",
                    number(&row["mbar_rmse_kbt"])
                ));
                ui.label(format!("TV {}", number(&row["total_variation"])));
                ui.label(format!(
                    "{}  ·  RMSE {} kBT",
                    l.tr(Msg::UmbrellaAnalytic),
                    number(&row["analytic_rmse_kbt"])
                ));
            });
            if let Some(warnings) = row["warnings"].as_array().filter(|x| !x.is_empty()) {
                ui.colored_label(
                    amber(),
                    warnings
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" · "),
                );
            }
            path_row(ui, l, &dir.join(case).join("index.html"));
        });
    }
    event
}

fn frame_results(ui: &mut Ui, l: UiLang, data: &Value, path: &Path) -> Option<Event> {
    let map = data["frames"].as_object()?;
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut event = None;
    for key in keys {
        let frame = &map[key];
        let pdb_name = frame["pdb"].as_str().unwrap_or("frame.pdb");
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!(
                "{pdb_name}   ·   #{}    x {}    y {}",
                frame["frame"],
                number(&frame["x"]),
                number(&frame["y"])
            ));
            if let Some(xyz_name) = frame["xyz"].as_str() {
                if ui.small_button(l.tr(Msg::UmbrellaOpenIn3dViewer)).clicked() {
                    event = Some(Event::OpenConformer(path.with_file_name(xyz_name)));
                    ui.ctx().request_repaint();
                }
            }
        });
        path_row(ui, l, &path.with_file_name(pdb_name));
    }
    event
}

fn surface_results(ui: &mut Ui, l: UiLang, out: &runner::Outcome, path: &Path) -> Option<Event> {
    let data = &out.summary;
    match out.task {
        Task::Coverage => {
            ui.strong(format!(
                "{}   {}/{}  ·  {}",
                l.tr(Msg::UmbrellaCoverageAcrossAllSeeds),
                data["covered"],
                data["seeds"],
                number(&data["coverage"])
            ));
            ui.label(format!(
                "Wilson 95%   [{} … {}]   ·   {} {}",
                number(&data["wilson_95"][0]),
                number(&data["wilson_95"][1]),
                data["valid_intervals"],
                l.tr(Msg::UmbrellaValidIntervals)
            ));
            ui.label(format!(
                "ΔF / kBT  {}   ·   RMSE / kBT  {}   ·   TV ≤ {}    {}/{}",
                number(&data["expected_delta_f_kbt"]),
                number(&data["rmse_kbt"]),
                number(&data["max_tv"]),
                data["tv_passes"],
                data["seeds"]
            ));
            path_row(ui, l, &path.with_file_name("seeds.csv"));
            path_row(ui, l, &path.with_file_name("protocol.json"));
        }
        Task::External | Task::Rotors => {
            ui.strong(format!("{}  {}", data["frames"], l.tr(Msg::Frames)));
            for axis in ["x", "y"] {
                let a = &data[axis];
                ui.label(format!(
                    "{}   ·   max |Δ| {:.3e} {}",
                    a["label"].as_str().unwrap_or(axis),
                    a["max_abs_error"].as_f64().unwrap_or_default(),
                    a["unit"].as_str().unwrap_or_default()
                ));
            }
            if out.task == Task::Rotors {
                path_row(ui, l, &path.with_file_name("rotors.pdb"));
                path_row(ui, l, &path.with_file_name("rotors.xtc"));
            }
        }
        Task::SurfaceCheck => {
            ui.label(format!(
                "TV {}   ·   max TV {}   ·   {} / {}",
                number(&data["total_variation"]),
                number(&data["max_tv"]),
                data["supported_cells"],
                data["total_cells"]
            ));
        }
        Task::Frames => return frame_results(ui, l, data, path),
        _ => unreachable!(),
    }
    None
}

fn summary(ui: &mut Ui, l: UiLang, out: &runner::Outcome, path: &Path) -> Option<Event> {
    let data = &out.summary;
    if data.is_null() {
        return None;
    }
    match out.task {
        Task::External | Task::Rotors | Task::SurfaceCheck | Task::Frames | Task::Coverage => {
            return surface_results(ui, l, out, path);
        }
        Task::Distance => {
            ui.label(format!(
                "{}  ·  {}   ·   Δt {} ps   ·   max |Δd| {:.3e} nm",
                l.tr(Msg::UmbrellaFrames),
                data["frames"],
                number(&data["dt"]),
                data["mdanalysis_max_abs_error_nm"]
                    .as_f64()
                    .unwrap_or_default()
            ));
        }
        Task::Study => return study(ui, l, data, path),
        Task::Mbar | Task::Thin => {
            let comparison = &data["comparison"];
            if comparison.is_object() {
                ui.label(format!(
                    "WHAM ↔ MBAR    RMSE {} kBT    TV {}",
                    number(&comparison["rmse_kbt"]),
                    number(&comparison["total_variation"])
                ));
            }
            ui.label(format!(
                "{}  ·  {}",
                l.tr(Msg::UmbrellaMbarOverlapGap),
                number(&data["overlap"]["spectral_gap"])
            ));
            if out.task == Task::Thin {
                path_row(ui, l, &path.with_file_name("thinned.csv"));
            }
            if let Some(notes) = data["warnings"].as_array() {
                for warning in notes.iter().filter_map(Value::as_str) {
                    ui.weak(warning);
                }
            }
        }
        Task::Benchmark => {
            ui.label(format!(
                "RMSE {} kBT    max |ΔF| {} kBT",
                number(&data["rmse_kbt"]),
                number(&data["max_abs_kbt"])
            ));
        }
        _ => {
            if let Some(windows) = data["windows"].as_array() {
                let samples: u64 = windows
                    .iter()
                    .filter_map(|v| v["samples"].as_u64())
                    .fold(0, u64::saturating_add);
                ui.strong(format!(
                    "{}  {}   ·   {samples}  {}",
                    windows.len(),
                    l.tr(Msg::UmbrellaWindows2),
                    l.tr(Msg::UmbrellaSamples)
                ));
                if data["bias_checked"] == false {
                    ui.colored_label(amber(), l.tr(Msg::UmbrellaNoBiasColumnChecked));
                }
            }
        }
    }
    None
}

impl Tools {
    pub(super) fn status(&mut self, ui: &mut Ui, l: UiLang) {
        if let Some(error) = &self.error {
            ui.colored_label(rose(), error);
        }
        if let Some(job) = &self.job {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.strong(job.task.title(l));
                ui.label(format!("{} s", job.started.elapsed().as_secs()));
                if ui
                    .add_enabled(!job.stopping(), Button::new(l.tr(Msg::LabStop)))
                    .clicked()
                {
                    job.stop();
                }
            });
            if matches!(job.task, Task::Study | Task::Coverage) {
                ui.weak(l.tr(Msg::UmbrellaCancellingStopsPythonAnActive));
            }
        }
        let Some(out) = &self.last else { return };
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong(out.task.title(l));
                if out.cancelled {
                    ui.colored_label(amber(), l.tr(Msg::UmbrellaCancelledPartialOutputs));
                } else if out.ok {
                    ui.colored_label(emerald(), l.tr(Msg::UmbrellaCompleted));
                } else {
                    ui.colored_label(rose(), l.tr(Msg::UmbrellaCheckFailed));
                }
            });
            if let Some(path) = &out.path {
                if out.ok || !out.summary.is_null() {
                    path_row(ui, l, path);
                    if let Some(event) = summary(ui, l, out, path) {
                        self.pending = Some(event);
                    }
                } else if let Some(dir) = path.parent() {
                    path_row(ui, l, dir);
                }
            }
            if !out.log.is_empty() {
                if out.task == Task::Check || !out.ok {
                    ui.monospace(&out.log);
                } else {
                    ui.collapsing(l.tr(Msg::UmbrellaRunLog), |ui| {
                        ui.monospace(&out.log);
                    });
                }
            }
        });
    }
}
