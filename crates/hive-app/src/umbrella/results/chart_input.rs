//! Pointer and keyboard interaction (zoom, pan, drag-box, cursor, anchor) for the WHAM chart.
use super::{chart::Plot, num, rows, theme, Bin, Results};
use egui::{pos2, Color32, Painter, PointerButton, Rect, Shape, Stroke, Ui};
use hive_analytics::umbrella::WindowHistogram;
use serde_json::Value;

pub(super) fn draw_window_hist(
    plot: &Plot,
    clip: &Painter,
    bins: &[Bin],
    hist: &WindowHistogram,
    vis: (usize, usize),
    style: (Color32, f32, f32),
) {
    let (color, weight, fill_alpha) = style;
    let mut pts = Vec::new();
    for (i, bin) in bins.iter().enumerate().take(vis.1 + 1).skip(vis.0) {
        let c = hist.counts.get(i).copied().unwrap_or(0);
        if c > 0 {
            let x = plot.x_cv(bin.center);
            let h = 40. * c as f32 / plot.max_count.max(1) as f32;
            let y = plot.count_base - h.max(1.);
            if fill_alpha > 0.0 {
                let half = (plot.dx_px() * 0.48).max(0.5);
                let r = Rect::from_min_max(pos2(x - half, y), pos2(x + half, plot.count_base));
                clip.rect_filled(r, 0., color.gamma_multiply(fill_alpha));
            }
            pts.push(pos2(x, y));
        } else if !pts.is_empty() {
            if pts.len() == 1 {
                clip.circle_filled(pts[0], weight.max(1.5), color);
            } else {
                clip.add(Shape::line(
                    std::mem::take(&mut pts),
                    Stroke::new(weight, color),
                ));
            }
            pts.clear();
        }
    }
    if pts.len() == 1 {
        clip.circle_filled(pts[0], weight.max(1.5), color);
    } else if pts.len() > 1 {
        clip.add(Shape::line(pts, Stroke::new(weight, color)));
    }
}

pub(super) fn support_windows(
    plot: &Plot,
    results: &Results,
    profile: &Value,
    bins: &[Bin],
    histograms: &[WindowHistogram],
    vis: (usize, usize),
) {
    let clip = plot.painter.with_clip_rect(plot.support_rect);
    let selected = results.selected_window.as_deref();
    let neighbor = selected.and_then(|sel| find_overlap_neighbor(profile, sel));
    let dim = selected.is_some();
    for (idx, h) in histograms.iter().enumerate() {
        if selected == Some(h.label.as_str())
            || neighbor.as_ref().is_some_and(|(n, _)| n == &h.label)
        {
            continue;
        }
        let alpha = if dim { 0.20 } else { 0.58 };
        let color = theme::plot_series(idx).gamma_multiply(alpha);
        draw_window_hist(plot, &clip, bins, h, vis, (color, 1.1, 0.0));
    }
    if let Some((ref nb_label, low)) = neighbor {
        if let Some(h) = histograms.iter().find(|h| &h.label == nb_label) {
            let color = if low {
                theme::amber()
            } else {
                theme::plot_series(1)
            };
            draw_window_hist(plot, &clip, bins, h, vis, (color, 1.8, 0.16));
        }
    }
    if let Some(sel) = selected {
        if let Some(h) = histograms.iter().find(|h| h.label == sel) {
            let color = theme::accent();
            draw_window_hist(plot, &clip, bins, h, vis, (color, 2.2, 0.24));
            let cx = plot.x_cv(h.center);
            clip.vline(
                cx,
                (plot.count_base - 40.)..=plot.count_base,
                Stroke::new(1.0, color.gamma_multiply(0.7)),
            );
        }
    }
}

pub(super) fn find_overlap_neighbor(profile: &Value, label: &str) -> Option<(String, bool)> {
    let pairs = rows(&profile["adjacent_overlap"]);
    if let Some(pair) = pairs.iter().find(|p| p["left"].as_str() == Some(label)) {
        let right = pair["right"].as_str()?.to_owned();
        let low = num(&pair["coefficient"]).is_some_and(|c| c < 0.1);
        return Some((right, low));
    }
    if let Some(pair) = pairs.iter().find(|p| p["right"].as_str() == Some(label)) {
        let left = pair["left"].as_str()?.to_owned();
        let low = num(&pair["coefficient"]).is_some_and(|c| c < 0.1);
        return Some((left, low));
    }
    None
}

fn handle_scroll(ui: &Ui, response: &egui::Response, plot: &Plot, results: &mut Results) {
    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
    if scroll.abs() <= 0.0 {
        return;
    }
    let modifiers = ui.input(|i| i.modifiers);
    let factor = if scroll > 0.0 { 0.85 } else { 1.18 };
    let hover = response.hover_pos().unwrap_or(plot.panel.center());
    if modifiers.shift || hover.x < plot.panel.left() {
        let pivot = plot.val_at(hover.y);
        let span = ((plot.high - plot.low) * factor).max(1e-6);
        let t = ((pivot - plot.low) / (plot.high - plot.low)).clamp(0., 1.);
        results.zoom_y = Some((pivot - span * t, pivot + span * (1.0 - t)));
    } else {
        let pivot = plot.cv_at(hover.x);
        let full_span = plot.domain_max - plot.domain_min;
        let min_span = (plot.bin_width * 2.0).min(full_span);
        let new_span = ((plot.x_max - plot.x_min) * factor).clamp(min_span, full_span);
        if new_span >= full_span * 0.995 {
            results.zoom_x = None;
        } else {
            let t = ((pivot - plot.x_min) / (plot.x_max - plot.x_min)).clamp(0., 1.);
            let mut lo = (pivot - new_span * t).clamp(plot.domain_min, plot.domain_max - new_span);
            let mut hi = lo + new_span;
            if hi > plot.domain_max {
                hi = plot.domain_max;
                lo = (hi - new_span).max(plot.domain_min);
            }
            results.zoom_x = Some((lo, hi));
        }
    }
}

fn handle_drag(ui: &Ui, response: &egui::Response, plot: &Plot, results: &mut Results) {
    let modifiers = ui.input(|i| i.modifiers);
    let panning = response.dragged_by(PointerButton::Middle)
        || response.dragged_by(PointerButton::Secondary)
        || (response.dragged_by(PointerButton::Primary) && modifiers.shift);
    if panning {
        let delta = response.drag_delta();
        if delta.x.abs() > 0.0 && results.zoom_x.is_some() {
            let span = plot.x_max - plot.x_min;
            let shift = -(delta.x / plot.panel.width()) as f64 * span;
            let lo = (plot.x_min + shift).clamp(plot.domain_min, plot.domain_max - span);
            results.zoom_x = Some((lo, lo + span));
        }
        if delta.y.abs() > 0.0 && results.zoom_y.is_some() {
            let span = plot.high - plot.low;
            let shift = (delta.y / plot.panel.height()) as f64 * span;
            results.zoom_y = Some((plot.low + shift, plot.high + shift));
        }
    } else if response.drag_started_by(PointerButton::Primary) {
        results.drag_start = response.interact_pointer_pos();
    } else if response.drag_stopped_by(PointerButton::Primary) {
        if let (Some(start), Some(end)) =
            (results.drag_start.take(), response.interact_pointer_pos())
        {
            if (end.x - start.x).abs() >= 6.0 {
                let lo = plot.cv_at(start.x.min(end.x));
                let hi = plot.cv_at(start.x.max(end.x));
                if hi - lo >= plot.bin_width * 1.5 {
                    results.zoom_x = Some((lo, hi));
                }
            }
            if (end.y - start.y).abs() >= 16.0 {
                let y_lo = plot.val_at(start.y.max(end.y));
                let y_hi = plot.val_at(start.y.min(end.y));
                if y_hi - y_lo > 1e-6 {
                    results.zoom_y = Some((y_lo, y_hi));
                }
            }
        }
    }
}

pub(super) fn handle_interaction(
    ui: &Ui,
    response: &egui::Response,
    plot: &Plot,
    results: &mut Results,
    bins: &[Bin],
    vis: (usize, usize),
) {
    if response.double_clicked() {
        results.reset_view();
        return;
    }
    if response.hovered() {
        handle_scroll(ui, response, plot, results);
    }
    handle_drag(ui, response, plot, results);
    if let Some(pos) = response.interact_pointer_pos() {
        let i = plot.index_at(pos.x, bins);
        if response.clicked() {
            results.cursor = i;
        }
        if response.secondary_clicked() && bins[i].count > 0 {
            results.anchor = Some(i);
        }
    }
    if response.clicked() || response.secondary_clicked() {
        response.request_focus();
    }
    if response.has_focus() {
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                response.id,
                egui::EventFilter {
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                    tab: false,
                },
            );
        });
        ui.input_mut(|input| {
            if input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft) {
                results.cursor = results.cursor.saturating_sub(1).clamp(vis.0, vis.1);
            }
            if input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight) {
                results.cursor = (results.cursor + 1).clamp(vis.0, vis.1);
            }
            if input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                && bins[results.cursor].count > 0
            {
                results.anchor = Some(results.cursor);
            }
        });
    }
}
