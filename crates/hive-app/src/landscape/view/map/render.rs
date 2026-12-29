use super::{contours::ContourSegment, viewport::Viewport, Quantity, TraceMode};
use crate::ui::theme;
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Ui};
use hive_analytics::landscape::{Axis, Cell, Region, Surface};

pub(super) fn colour(t: f64) -> Color32 {
    let stops: [[f64; 3]; 6] = [
        [31., 27., 72.],
        [60., 65., 141.],
        [38., 125., 166.],
        [39., 173., 145.],
        [159., 212., 102.],
        [255., 227., 107.],
    ];
    let v = t.clamp(0., 1.) * 5.;
    let i = (v as usize).min(4);
    let mix =
        |k: usize| (stops[i][k] + (stops[i + 1][k] - stops[i][k]) * (v - i as f64)).round() as u8;
    Color32::from_rgb(mix(0), mix(1), mix(2))
}

/// Diverging blue-white-red colormap for signed values `t` in `[-1.0, 1.0]`.
pub(super) fn diverging_colour(t: f64) -> Color32 {
    let t = t.clamp(-1.0, 1.0);
    let stops: [[f64; 3]; 5] = [
        [43., 92., 176.],
        [114., 166., 222.],
        [240., 242., 246.],
        [232., 142., 114.],
        [194., 54., 56.],
    ];
    let v = (t + 1.0) * 2.0;
    let i = (v as usize).min(3);
    let f = v - i as f64;
    let mix = |k: usize| (stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f).round() as u8;
    Color32::from_rgb(mix(0), mix(1), mix(2))
}

pub(super) fn value(x: f64) -> String {
    if x == 0. {
        "0".into()
    } else if !(0.001..10000.).contains(&x.abs()) {
        format!("{x:.2e}")
    } else {
        format!("{x:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    }
}

pub(super) fn bin_bounds(axis: Axis, index: usize) -> String {
    let lo = axis.min + index as f64 * axis.width();
    let hi = if index + 1 == axis.bins {
        axis.max
    } else {
        axis.min + (index + 1) as f64 * axis.width()
    };
    let close = if index + 1 == axis.bins && !axis.periodic {
        "]"
    } else {
        ")"
    };
    format!("[{}, {}{close}", value(lo), value(hi))
}

pub(super) fn label(ui: &Ui, pos: Pos2, align: Align2, text: impl ToString) {
    ui.painter().text(
        pos,
        align,
        text.to_string(),
        FontId::proportional(12.),
        theme::text_secondary(),
    );
}

pub(super) fn outlined(painter: &egui::Painter, r: Rect, color: Color32) {
    painter.rect_stroke(
        r,
        0.,
        Stroke::new(3.5, Color32::from_black_alpha(195)),
        StrokeKind::Middle,
    );
    painter.rect_stroke(r, 0., Stroke::new(1.9, color), StrokeKind::Middle);
}

fn pieces(start: usize, end: usize, n: usize) -> Vec<(usize, usize)> {
    if start <= end {
        vec![(start, end + 1)]
    } else {
        vec![(0, end + 1), (start, n)]
    }
}

pub(super) fn outline_region(
    ui: &Ui,
    area: Rect,
    vp: Viewport,
    s: &Surface,
    region: Region,
    name: &str,
    color: Color32,
) {
    let painter = ui.painter().with_clip_rect(area);
    let inv_nx = 1.0 / s.x.bins as f32;
    let inv_ny = 1.0 / s.y.bins as f32;
    for (x0, x1) in pieces(region.x_start, region.x_end, s.x.bins) {
        for (y0, y1) in pieces(region.y_start, region.y_end, s.y.bins) {
            let tl = vp.uv_to_screen(area, x0 as f32 * inv_nx, y1 as f32 * inv_ny);
            let br = vp.uv_to_screen(area, x1 as f32 * inv_nx, y0 as f32 * inv_ny);
            let r = Rect::from_min_max(tl, br);
            if !r.intersects(area) {
                continue;
            }
            outlined(&painter, r, color);
            let clipped = r.intersect(area);
            if clipped.width() > 20. && clipped.height() > 20. {
                let p = clipped.left_top() + vec2(10., 10.);
                painter.circle_filled(p, 8., Color32::from_black_alpha(220));
                painter.text(
                    p,
                    Align2::CENTER_CENTER,
                    name,
                    FontId::proportional(12.),
                    color,
                );
            }
        }
    }
}

pub(super) fn draw_contours(ui: &Ui, area: Rect, vp: Viewport, segments: &[ContourSegment]) {
    if segments.is_empty() {
        return;
    }
    let painter = ui.painter().with_clip_rect(area);
    let stroke = Stroke::new(1.1, Color32::from_rgba_unmultiplied(245, 248, 255, 165));
    for seg in segments {
        if (seg.a[0] < vp.u0 && seg.b[0] < vp.u0)
            || (seg.a[0] > vp.u1 && seg.b[0] > vp.u1)
            || (seg.a[1] < vp.v0 && seg.b[1] < vp.v0)
            || (seg.a[1] > vp.v1 && seg.b[1] > vp.v1)
        {
            continue;
        }
        let p0 = vp.uv_to_screen(area, seg.a[0], seg.a[1]);
        let p1 = vp.uv_to_screen(area, seg.b[0], seg.b[1]);
        painter.line_segment([p0, p1], stroke);
    }
}

fn draw_x_trace(painter: &egui::Painter, r: Rect, vp: Viewport, values: &[f64], color: Color32) {
    let peak = values.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 0.0 || values.is_empty() {
        return;
    }
    let n = values.len() as f32;
    let strip = Rect::from_min_max(
        pos2(r.left(), r.top() - 38.0),
        pos2(r.right(), r.top() - 4.0),
    );
    let pts: Vec<Pos2> = values
        .iter()
        .enumerate()
        .filter_map(|(i, &val)| {
            let u = (i as f32 + 0.5) / n;
            if u < vp.u0 - 1.0 / n || u > vp.u1 + 1.0 / n {
                return None;
            }
            let x = r.left() + ((u - vp.u0) / vp.span_u()) * r.width();
            let y = r.top() - 6.0 - 29.0 * (val / peak) as f32;
            Some(pos2(x, y))
        })
        .collect();
    if pts.len() >= 2 {
        painter
            .with_clip_rect(strip)
            .add(egui::Shape::line(pts, Stroke::new(1.6, color)));
    }
}

fn draw_y_trace(painter: &egui::Painter, r: Rect, vp: Viewport, values: &[f64], color: Color32) {
    let peak = values.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 0.0 || values.is_empty() {
        return;
    }
    let n = values.len() as f32;
    let strip = Rect::from_min_max(
        pos2(r.right() + 4.0, r.top()),
        pos2(r.right() + 38.0, r.bottom()),
    );
    let pts: Vec<Pos2> = values
        .iter()
        .enumerate()
        .filter_map(|(j, &val)| {
            let v = (j as f32 + 0.5) / n;
            if v < vp.v0 - 1.0 / n || v > vp.v1 + 1.0 / n {
                return None;
            }
            let x = r.right() + 6.0 + 29.0 * (val / peak) as f32;
            let y = r.bottom() - ((v - vp.v0) / vp.span_v()) * r.height();
            Some(pos2(x, y))
        })
        .collect();
    if pts.len() >= 2 {
        painter
            .with_clip_rect(strip)
            .add(egui::Shape::line(pts, Stroke::new(1.6, color)));
    }
}

pub(super) fn marginals_and_slices(
    ui: &Ui,
    s: &Surface,
    r: Rect,
    vp: Viewport,
    cursor: Option<(usize, usize)>,
    trace_mode: TraceMode,
) {
    let painter = ui.painter();
    if matches!(trace_mode, TraceMode::Marginals | TraceMode::Both) {
        let mx: Vec<f64> = s.marginal_x.iter().map(|c| c.probability).collect();
        let my: Vec<f64> = s.marginal_y.iter().map(|c| c.probability).collect();
        draw_x_trace(painter, r, vp, &mx, theme::accent());
        draw_y_trace(painter, r, vp, &my, theme::accent());
    }
    if matches!(trace_mode, TraceMode::Slices | TraceMode::Both) {
        if let Some((ix, iy)) = cursor {
            let row_slice: Vec<f64> = (0..s.x.bins)
                .map(|i| s.cells[iy * s.x.bins + i].probability)
                .collect();
            let col_slice: Vec<f64> = (0..s.y.bins)
                .map(|j| s.cells[j * s.x.bins + ix].probability)
                .collect();
            draw_x_trace(painter, r, vp, &row_slice, theme::amber());
            draw_y_trace(painter, r, vp, &col_slice, theme::amber());
        }
    }
    let x_lo = s.x.min + (s.x.max - s.x.min) * vp.u0 as f64;
    let x_hi = s.x.min + (s.x.max - s.x.min) * vp.u1 as f64;
    let y_lo = s.y.min + (s.y.max - s.y.min) * vp.v0 as f64;
    let y_hi = s.y.min + (s.y.max - s.y.min) * vp.v1 as f64;
    for tick in 0..=4 {
        let t = tick as f32 / 4.;
        let axis = |lo, hi| value(lo + (hi - lo) * t as f64);
        label(
            ui,
            pos2(r.left() + t * r.width(), r.bottom() + 4.),
            Align2::CENTER_TOP,
            axis(x_lo, x_hi),
        );
        label(
            ui,
            pos2(r.left() - 6., r.bottom() - t * r.height()),
            Align2::RIGHT_CENTER,
            axis(y_lo, y_hi),
        );
    }
    label(ui, r.left_top() - vec2(16., 24.), Align2::RIGHT_CENTER, "Y");
    label(ui, r.right_bottom() + vec2(22., 5.), Align2::LEFT_TOP, "X");
}

pub(super) fn legend(ui: &Ui, box_rect: Rect, mode: Quantity, scale_max: f64, capped: bool) {
    let start = box_rect.left() + 68.;
    let end = box_rect.right() - 42.;
    let y = box_rect.bottom() - 18.;
    label(ui, pos2(start - 6., y), Align2::RIGHT_CENTER, mode.symbol());
    for i in 0..100 {
        let f = i as f32 / 100.;
        let col = if mode == Quantity::SplitDiff {
            diverging_colour(f as f64 * 2.0 - 1.0)
        } else {
            let t = if mode == Quantity::Energy { 1. - f } else { f };
            colour(t.into())
        };
        ui.painter().rect_filled(
            Rect::from_min_size(
                pos2(start + (end - start) * f, y - 4.),
                vec2((end - start) * 0.01 + 0.5, 8.),
            ),
            0.,
            col,
        );
    }
    if mode == Quantity::SplitDiff {
        label(
            ui,
            pos2(start, y + 4.),
            Align2::LEFT_TOP,
            format!("-{}", value(scale_max)),
        );
        label(
            ui,
            pos2(0.5 * (start + end), y + 4.),
            Align2::CENTER_TOP,
            "0",
        );
        label(
            ui,
            pos2(end, y + 4.),
            Align2::RIGHT_TOP,
            format!("+{}", value(scale_max)),
        );
    } else {
        label(ui, pos2(start, y + 4.), Align2::LEFT_TOP, "0");
        let high = if capped {
            format!("≥{}", value(scale_max))
        } else {
            value(scale_max)
        };
        label(ui, pos2(end, y + 4.), Align2::RIGHT_TOP, high);
    }
}

pub(super) fn cell_value(mode: Quantity, c: &Cell) -> Option<f64> {
    match mode {
        Quantity::Energy => c.free_energy_kbt,
        Quantity::Mass => c.free_energy_kbt.map(|_| c.probability),
        Quantity::Count => (c.count > 0).then_some(c.count as f64),
        Quantity::Support => c.free_energy_kbt.map(|_| c.kish_ess),
        Quantity::SplitDiff => None,
    }
}
