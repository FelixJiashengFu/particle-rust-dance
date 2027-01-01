use super::super::Msg;
use super::plot;
use crate::ui::{i18n::UiLang, theme::text_secondary};
use egui::{Button, RichText, TextEdit, Ui};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::BTreeSet;

pub(super) const PAGE_SIZE: usize = 50;
pub(super) type Column = (&'static str, &'static str);

#[derive(Default)]
pub(super) struct TableState {
    pub(super) sort_col: Option<String>,
    pub(super) sort_asc: bool,
    pub(super) filter_text: String,
    pub(super) page: usize,
}

impl TableState {
    pub(super) fn toggle_sort(&mut self, key: &str) {
        if self.sort_col.as_deref() == Some(key) {
            self.sort_asc = !self.sort_asc;
        } else {
            self.sort_col = Some(key.to_owned());
            self.sort_asc = true;
        }
        self.page = 0;
    }
}

pub(super) enum RowAction {
    None,
    ToggleTrace(usize),
    ToggleCondition(String),
}

pub(super) fn compare_values(a: &Value, b: &Value, asc: bool) -> Ordering {
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Null, _) => Ordering::Greater,
        (_, Value::Null) => Ordering::Less,
        (Value::Number(na), Value::Number(nb)) => {
            let ord = match (na.as_f64(), nb.as_f64()) {
                (Some(fa), Some(fb)) => fa.total_cmp(&fb),
                _ => na.to_string().cmp(&nb.to_string()),
            };
            if asc {
                ord
            } else {
                ord.reverse()
            }
        }
        _ => {
            let sa = a
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| a.to_string());
            let sb = b
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| b.to_string());
            let ord = sa
                .to_lowercase()
                .cmp(&sb.to_lowercase())
                .then_with(|| sa.cmp(&sb));
            if asc {
                ord
            } else {
                ord.reverse()
            }
        }
    }
}

pub(super) fn format_cell(row: &Value, key: &str, l: UiLang) -> String {
    if key == "component" {
        plot::label(row, l)
    } else if matches!(key, "km_status" | "projection_status") {
        super::messages::status(l, row[key].as_str().unwrap_or("—"))
    } else {
        format_value(&row[key])
    }
}

pub(super) fn visible_indices(
    rows: &[Value],
    columns: &[Column],
    l: UiLang,
    condition: Option<&str>,
    state: &TableState,
) -> Vec<usize> {
    let needle = state.filter_text.trim().to_lowercase();
    let mut indices: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| {
            if let Some(cond) = condition {
                if row["condition"].as_str() != Some(cond) {
                    return false;
                }
            }
            if needle.is_empty() {
                return true;
            }
            columns
                .iter()
                .any(|(key, _)| format_cell(row, key, l).to_lowercase().contains(&needle))
        })
        .map(|(i, _)| i)
        .collect();
    if let Some(col) = state.sort_col.as_deref() {
        let asc = state.sort_asc;
        indices.sort_by(|&a, &b| {
            compare_values(&rows[a][col], &rows[b][col], asc).then_with(|| a.cmp(&b))
        });
    }
    indices
}

pub(super) struct TableView<'a> {
    pub(super) rows: &'a [Value],
    pub(super) columns: &'a [Column],
    pub(super) grouped: bool,
    pub(super) condition: Option<&'a str>,
    pub(super) selected_traces: &'a BTreeSet<usize>,
    pub(super) state: &'a mut TableState,
}

fn render_filter_and_pager(
    ui: &mut Ui,
    l: UiLang,
    state: &mut TableState,
    total: usize,
) -> (usize, usize) {
    ui.horizontal_wrapped(|ui| {
        let resp = ui.add(
            TextEdit::singleline(&mut state.filter_text)
                .desired_width(180.)
                .hint_text(l.tr(Msg::EnergyFilterRows)),
        );
        if resp.changed() {
            state.page = 0;
        }
        if !state.filter_text.is_empty() && ui.small_button("×").clicked() {
            state.filter_text.clear();
            state.page = 0;
        }
    });
    let max_page = total.saturating_sub(1) / PAGE_SIZE;
    if state.page > max_page {
        state.page = max_page;
    }
    let start = state.page * PAGE_SIZE;
    let end = (start + PAGE_SIZE).min(total);
    if total > PAGE_SIZE {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(state.page > 0, Button::new(l.tr(Msg::EnergyPrevPage)))
                .clicked()
            {
                state.page = state.page.saturating_sub(1);
            }
            ui.weak(format!("{}–{} / {}", start + 1, end, total));
            if ui
                .add_enabled(
                    state.page < max_page,
                    Button::new(l.tr(Msg::EnergyNextPage)),
                )
                .clicked()
            {
                state.page += 1;
            }
        });
    }
    (start, end)
}

pub(super) fn show(ui: &mut Ui, l: UiLang, view: TableView<'_>) -> RowAction {
    let TableView {
        rows,
        columns,
        grouped,
        condition,
        selected_traces,
        state,
    } = view;
    let mut action = RowAction::None;
    let indices = visible_indices(rows, columns, l, condition, state);
    let total = indices.len();
    let (start, end) = render_filter_and_pager(ui, l, state, total);
    let page_slice = &indices[start..end];
    egui::ScrollArea::horizontal()
        .id_salt(("energy-table", grouped))
        .show(ui, |ui| {
            egui::Grid::new(("energy-grid", grouped, columns))
                .striped(true)
                .spacing([14., 6.])
                .show(ui, |ui| {
                    for &(key, title) in columns {
                        let indicator = if state.sort_col.as_deref() == Some(key) {
                            if state.sort_asc {
                                " ▲"
                            } else {
                                " ▼"
                            }
                        } else {
                            ""
                        };
                        let label = RichText::new(format!("{title}{indicator}"))
                            .strong()
                            .color(text_secondary());
                        if ui.add(Button::new(label).frame(false)).clicked() {
                            state.toggle_sort(key);
                        }
                    }
                    ui.end_row();
                    for &orig_idx in page_slice {
                        let row = &rows[orig_idx];
                        let is_selected = if grouped {
                            condition.is_some() && row["condition"].as_str() == condition
                        } else {
                            selected_traces.contains(&orig_idx)
                        };
                        let mut row_clicked = false;
                        for &(key, _) in columns {
                            let value = format_cell(row, key, l);
                            if ui
                                .selectable_label(is_selected, RichText::new(value).size(14.))
                                .clicked()
                            {
                                row_clicked = true;
                            }
                        }
                        if row_clicked {
                            action = if grouped {
                                RowAction::ToggleCondition(
                                    row["condition"].as_str().unwrap_or_default().to_owned(),
                                )
                            } else {
                                RowAction::ToggleTrace(orig_idx)
                            };
                        }
                        ui.end_row();
                    }
                });
        });

    if total == 0 {
        ui.weak(l.tr(Msg::EnergyEmpty));
    }
    action
}

fn format_value(v: &Value) -> String {
    match v {
        Value::Null => "—".to_owned(),
        Value::String(s) => s.chars().take(60).collect(),
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or_default();
            if x != 0. && !(0.001..1e6).contains(&x.abs()) {
                format!("{x:.4e}")
            } else {
                format!("{x:.6}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned()
            }
        }
        _ => v.to_string(),
    }
}
