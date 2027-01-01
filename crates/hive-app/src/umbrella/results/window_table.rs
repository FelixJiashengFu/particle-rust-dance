//! Interactive window overlap table linked to per-window histograms and window exclusion.
use super::{display, num, rows, theme, tr, Results, ResultsAction, ResultsInput, Ui, UiLang};
use hive_analytics::umbrella::WindowHistogram;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WinSortCol {
    Center,
    Overlap,
}

#[derive(Clone, Copy)]
pub(super) struct WindowTableState {
    pub sort: (WinSortCol, bool),
    pub low_overlap_only: bool,
}

impl Default for WindowTableState {
    fn default() -> Self {
        Self {
            sort: (WinSortCol::Center, true),
            low_overlap_only: false,
        }
    }
}

struct WindowRow<'a> {
    label: String,
    active: bool,
    center: Option<f64>,
    overlap_next: Option<f64>,
    low_overlap: bool,
    count: Option<u64>,
    kappa: Option<f64>,
    stride: Option<u64>,
    offset: Option<f64>,
    hist: Option<&'a WindowHistogram>,
}

fn build_rows<'a>(input: &'a ResultsInput<'a>) -> Vec<WindowRow<'a>> {
    let profile = input.profile;
    let hist_map: HashMap<&str, &WindowHistogram> = input
        .histograms
        .iter()
        .map(|h| (h.label.as_str(), h))
        .collect();
    let mut next_overlap: HashMap<&str, f64> = HashMap::new();
    let mut prev_overlap: HashMap<&str, f64> = HashMap::new();
    for pair in rows(&profile["adjacent_overlap"]) {
        if let (Some(l), Some(r), Some(c)) = (
            pair["left"].as_str(),
            pair["right"].as_str(),
            num(&pair["coefficient"]),
        ) {
            next_overlap.insert(l, c);
            prev_overlap.insert(r, c);
        }
    }
    let sampling = rows(&profile["sampling"]);
    let active_windows = rows(&profile["windows"]);
    let mut out = Vec::with_capacity(active_windows.len() + input.excluded.len());
    let mut seen = std::collections::HashSet::new();
    for (i, w) in active_windows.iter().enumerate() {
        let label = w["label"].as_str().unwrap_or("—").to_owned();
        seen.insert(label.clone());
        let ov_next = next_overlap
            .get(label.as_str())
            .copied()
            .or_else(|| num(&profile["adjacent_overlap"][i]["coefficient"]));
        let ov_prev = prev_overlap.get(label.as_str()).copied();
        let low = ov_next.is_some_and(|x| x < 0.1) || ov_prev.is_some_and(|x| x < 0.1);
        out.push(WindowRow {
            hist: hist_map.get(label.as_str()).copied(),
            label,
            active: true,
            center: num(&w["center"]),
            overlap_next: ov_next,
            low_overlap: low,
            count: w["count"].as_u64(),
            kappa: num(&w["kappa"]),
            stride: sampling.get(i).and_then(|s| s["stride"].as_u64()),
            offset: num(&w["offset_kbt"]),
        });
    }
    for label in input.all_windows {
        if !seen.contains(label) && input.excluded.contains(label) {
            out.push(WindowRow {
                label: label.clone(),
                active: false,
                center: None,
                overlap_next: None,
                low_overlap: false,
                count: None,
                kappa: None,
                stride: None,
                offset: None,
                hist: None,
            });
        }
    }
    out
}

fn sort_rows(rows: &mut [WindowRow<'_>], (col, asc): (WinSortCol, bool)) {
    rows.sort_by(|a, b| {
        let ord = match col {
            WinSortCol::Center => match (a.center, b.center) {
                (Some(x), Some(y)) => x.total_cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.label.cmp(&b.label),
            },
            WinSortCol::Overlap => match (a.overlap_next, b.overlap_next) {
                (Some(x), Some(y)) => x.total_cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.label.cmp(&b.label),
            },
        };
        if asc {
            ord
        } else {
            ord.reverse()
        }
    });
}

fn sort_header(ui: &mut Ui, label: &str, col: WinSortCol, state: &mut (WinSortCol, bool)) {
    let text = if state.0 == col {
        let arrow = if state.1 { "▲" } else { "▼" };
        format!("{label} {arrow}")
    } else {
        label.to_owned()
    };
    if ui.selectable_label(state.0 == col, text).clicked() {
        if state.0 == col {
            state.1 = !state.1;
        } else {
            *state = (col, true);
        }
    }
}

fn render_window_row(
    ui: &mut Ui,
    row: &WindowRow<'_>,
    input: &ResultsInput<'_>,
    results: &mut Results,
    action: &mut ResultsAction,
) {
    let mut included = !input.excluded.contains(&row.label);
    if ui.checkbox(&mut included, "").changed() {
        action.toggle_window = Some(row.label.clone());
    }
    let selected = results.selected_window.as_deref() == Some(row.label.as_str());
    if row.active {
        if ui.selectable_label(selected, &row.label).clicked() {
            if selected {
                results.selected_window = None;
            } else {
                results.selected_window = Some(row.label.clone());
                results.window_histograms = true;
            }
        }
    } else {
        ui.weak(&row.label);
    }
    ui.monospace(display(row.center));
    if let Some(h) = row.hist {
        let resp = ui.monospace(format!(
            "{} ± {}",
            display(Some(h.mean)),
            display(Some(h.std_dev))
        ));
        let range_tip = format!("[{} … {}]", display(Some(h.min)), display(Some(h.max)));
        crate::ui::glass::accessible_popover_text(ui, &resp, &range_tip);
    } else {
        ui.weak("—");
    }
    if let Some(x) = row.overlap_next {
        let color = if x < 0.1 {
            theme::amber()
        } else {
            theme::plot_series(0)
        };
        ui.add(
            egui::ProgressBar::new(x as f32)
                .desired_width(130.)
                .fill(color.gamma_multiply(0.42))
                .text(format!("{x:.3}")),
        );
    } else {
        ui.weak("—");
    }
    ui.monospace(
        row.count
            .map(|n| n.to_string())
            .unwrap_or_else(|| "—".into()),
    );
    ui.monospace(display(row.kappa));
    ui.monospace(
        row.stride
            .map(|s| s.to_string())
            .unwrap_or_else(|| "—".into()),
    );
    ui.monospace(display(row.offset));
    ui.end_row();
}

pub(super) fn show(
    ui: &mut Ui,
    l: UiLang,
    input: &ResultsInput<'_>,
    results: &mut Results,
    action: &mut ResultsAction,
) {
    let mut list = build_rows(input);
    let low_count = list.iter().filter(|r| r.low_overlap).count();
    ui.horizontal_wrapped(|ui| {
        let low_lbl = tr(
            l,
            "Overlap < 0.10",
            "重叠度 < 0.10",
            "Recouvrement < 0,10",
            "Überlappung < 0,10",
            "Перекриття < 0,10",
        );
        ui.toggle_value(
            &mut results.table.windows.low_overlap_only,
            format!("{low_lbl} ({low_count})"),
        );
        if results.selected_window.is_some() {
            let clear = tr(
                l,
                "Clear selection",
                "取消高亮",
                "Effacer la sélection",
                "Auswahl aufheben",
                "Зняти вибір",
            );
            if ui.small_button(clear).clicked() {
                results.selected_window = None;
            }
        }
    });
    if results.table.windows.low_overlap_only {
        list.retain(|r| r.low_overlap);
    }
    sort_rows(&mut list, results.table.windows.sort);
    let next = tr(
        l,
        "Overlap with next",
        "与下一窗口的重叠度",
        "Avec la suivante",
        "Mit nächstem Fenster",
        "З наступним вікном",
    );
    let center = tr(l, "Center", "中心", "Centre", "Zentrum", "Центр");
    let mean_sd = tr(
        l,
        "Mean ± SD",
        "均值 ± 标准差",
        "Moy. ± ÉT",
        "Mittel ± SD",
        "Сер. ± СВ",
    );
    let stride = tr(l, "Stride", "步幅", "Pas", "Schrittweite", "Крок");
    let use_col = tr(l, "Use", "启用", "Actif", "Aktiv", "Вкл.");
    egui::ScrollArea::horizontal()
        .id_salt("wham-windows")
        .show(ui, |ui| {
            egui::Grid::new("wham-overlap-rows")
                .striped(true)
                .spacing(egui::vec2(14., 6.))
                .show(ui, |ui| {
                    ui.strong(use_col);
                    ui.strong("ID");
                    sort_header(
                        ui,
                        center,
                        WinSortCol::Center,
                        &mut results.table.windows.sort,
                    );
                    ui.strong(mean_sd);
                    sort_header(
                        ui,
                        next,
                        WinSortCol::Overlap,
                        &mut results.table.windows.sort,
                    );
                    for field in ["N", "κ", stride, "f / kBT"] {
                        ui.strong(field);
                    }
                    ui.end_row();
                    for row in &list {
                        render_window_row(ui, row, input, results, action);
                    }
                });
        });
}
