use super::{theme, tr, Series, Settings, UiLang};
use egui::{pos2, vec2, Align2, Color32, FontId, Rect, Sense, Stroke, Ui};

const MAX_BUCKETS: usize = 512;

#[derive(Clone, Copy)]
struct Bucket {
    t: f64,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
}

#[derive(Default)]
pub(super) struct TimeSeries {
    sha256: String,
    buckets: Vec<Bucket>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    drag: Option<Handle>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    Start,
    End,
}

impl TimeSeries {
    fn ensure_cache(&mut self, data: &Series) {
        if self.sha256 == data.sha256 && !self.buckets.is_empty() {
            return;
        }
        self.sha256 = data.sha256.clone();
        self.buckets.clear();
        let n = data.observations.len();
        if n == 0 {
            return;
        }
        let count = n.min(MAX_BUCKETS);
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        let mut y_lo = f64::INFINITY;
        let mut y_hi = f64::NEG_INFINITY;
        for b in 0..count {
            let lo = b * n / count;
            let hi = ((b + 1) * n / count).max(lo + 1).min(n);
            let mut bx_lo = f64::INFINITY;
            let mut bx_hi = f64::NEG_INFINITY;
            let mut by_lo = f64::INFINITY;
            let mut by_hi = f64::NEG_INFINITY;
            for obs in &data.observations[lo..hi] {
                bx_lo = bx_lo.min(obs.x);
                bx_hi = bx_hi.max(obs.x);
                by_lo = by_lo.min(obs.y);
                by_hi = by_hi.max(obs.y);
            }
            x_lo = x_lo.min(bx_lo);
            x_hi = x_hi.max(bx_hi);
            y_lo = y_lo.min(by_lo);
            y_hi = y_hi.max(by_hi);
            let mid = (lo + hi - 1) / 2;
            self.buckets.push(Bucket {
                t: data.times[mid],
                x_min: bx_lo,
                x_max: bx_hi,
                y_min: by_lo,
                y_max: by_hi,
            });
        }
        if (x_hi - x_lo).abs() < 1e-12 {
            x_lo -= 0.5;
            x_hi += 0.5;
        }
        if (y_hi - y_lo).abs() < 1e-12 {
            y_lo -= 0.5;
            y_hi += 0.5;
        }
        self.x_range = (x_lo, x_hi);
        self.y_range = (y_lo, y_hi);
    }

    pub(super) fn draw(&mut self, ui: &mut Ui, l: UiLang, data: &Series, draft: &mut Settings) {
        self.ensure_cache(data);
        if self.buckets.is_empty() || data.times.len() < 2 {
            return;
        }
        let n = data.observations.len();
        let indexed = data.metadata["time_kind"] == "index";
        let t_min = data.times[0];
        let t_max = data.times[n - 1];
        let t_span = (t_max - t_min).max(1e-12);

        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong(tr(
                    l,
                    "CV time series & trim",
                    "集合变量时间序列与裁剪",
                    "Séries temporelles & découpe",
                    "CV-Zeitreihen & Zuschnitt",
                    "Часові ряди CV та обрізка",
                ));
                let t0 = data.times[draft.first.min(n - 1)];
                let t1 = data.times[draft.last.min(n - 1)];
                let suffix = if indexed { "" } else { " ps" };
                ui.weak(format!(
                    "{t0:.2} → {t1:.2}{suffix}  ({}–{})",
                    draft.first, draft.last
                ));
                if (draft.first > 0 || draft.last + 1 < n)
                    && ui
                        .small_button(tr(
                            l,
                            "Full range",
                            "完整区间",
                            "Tout",
                            "Gesamt",
                            "Весь діапазон",
                        ))
                        .clicked()
                {
                    draft.first = 0;
                    draft.last = n - 1;
                }
            });
            ui.add_space(4.);

            let width = ui.available_width().max(180.);
            let (outer, resp) = ui.allocate_exact_size(vec2(width, 136.), Sense::click_and_drag());
            let plot = Rect::from_min_max(outer.min + vec2(44., 6.), outer.max - vec2(10., 22.));
            self.handle_trim(&resp, plot, n, draft);
            self.paint_plot(ui.painter(), plot, (t_min, t_span, indexed), n, draft);
        });
    }

    fn handle_trim(&mut self, resp: &egui::Response, plot: Rect, n: usize, draft: &mut Settings) {
        let row_to_x = |row: usize| plot.left() + (row as f32 / (n - 1) as f32) * plot.width();
        let x_to_row = |px: f32| {
            let frac = ((px - plot.left()) / plot.width().max(1.0)).clamp(0.0, 1.0);
            (frac * (n - 1) as f32).round() as usize
        };
        let x0 = row_to_x(draft.first.min(n - 1));
        let x1 = row_to_x(draft.last.min(n - 1));
        if resp.drag_started() || resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.drag = Some(if (pos.x - x0).abs() <= (pos.x - x1).abs() {
                    Handle::Start
                } else {
                    Handle::End
                });
            }
        }
        if let (Some(handle), Some(pos)) = (self.drag, resp.interact_pointer_pos()) {
            if resp.dragged() || resp.clicked() {
                let row = x_to_row(pos.x);
                match handle {
                    Handle::Start => draft.first = row.min(draft.last.saturating_sub(1)),
                    Handle::End => draft.last = row.max((draft.first + 1).min(n - 1)),
                }
            }
        }
        if resp.drag_stopped() {
            self.drag = None;
        }
    }

    fn paint_plot(
        &self,
        painter: &egui::Painter,
        plot: Rect,
        time: (f64, f64, bool),
        n: usize,
        draft: &Settings,
    ) {
        let (t_min, t_span, indexed) = time;
        let gap = 8.;
        let band_h = ((plot.height() - gap) * 0.5).max(20.);
        let rect_x = Rect::from_min_size(plot.min, vec2(plot.width(), band_h));
        let rect_y = Rect::from_min_size(
            pos2(plot.left(), plot.top() + band_h + gap),
            vec2(plot.width(), band_h),
        );
        let bg = Color32::from_rgba_unmultiplied(18, 22, 30, 140);
        painter.rect_filled(rect_x, 2., bg);
        painter.rect_filled(rect_y, 2., bg);

        self.paint_band(painter, rect_x, t_min, t_span, true, theme::accent());
        self.paint_band(painter, rect_y, t_min, t_span, false, theme::amber());

        let row_to_x = |row: usize| plot.left() + (row as f32 / (n - 1) as f32) * plot.width();
        let x0 = row_to_x(draft.first.min(n - 1));
        let x1 = row_to_x(draft.last.min(n - 1));
        let shade = Color32::from_rgba_unmultiplied(10, 12, 18, 145);
        for band in [rect_x, rect_y] {
            if x0 > band.left() {
                painter.rect_filled(
                    Rect::from_min_max(band.left_top(), pos2(x0, band.bottom())),
                    0.,
                    shade,
                );
            }
            if x1 < band.right() {
                painter.rect_filled(
                    Rect::from_min_max(pos2(x1, band.top()), band.right_bottom()),
                    0.,
                    shade,
                );
            }
        }
        let handle_stroke = Stroke::new(2.0, Color32::from_rgb(245, 248, 255));
        painter.line_segment(
            [pos2(x0, plot.top()), pos2(x0, plot.bottom())],
            handle_stroke,
        );
        painter.line_segment(
            [pos2(x1, plot.top()), pos2(x1, plot.bottom())],
            handle_stroke,
        );

        let font = FontId::proportional(11.);
        painter.text(
            pos2(rect_x.left() - 6., rect_x.center().y),
            Align2::RIGHT_CENTER,
            "X",
            font.clone(),
            theme::accent(),
        );
        painter.text(
            pos2(rect_y.left() - 6., rect_y.center().y),
            Align2::RIGHT_CENTER,
            "Y",
            font.clone(),
            theme::amber(),
        );

        let unit = if indexed { "" } else { " ps" };
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let t = t_min + t_span * frac as f64;
            let align = match k {
                0 => Align2::LEFT_TOP,
                4 => Align2::RIGHT_TOP,
                _ => Align2::CENTER_TOP,
            };
            painter.text(
                pos2(plot.left() + frac * plot.width(), plot.bottom() + 4.),
                align,
                format!("{t:.1}{unit}"),
                font.clone(),
                theme::text_secondary(),
            );
        }
    }

    fn paint_band(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        t_min: f64,
        t_span: f64,
        is_x: bool,
        color: Color32,
    ) {
        let (v_lo, v_hi) = if is_x { self.x_range } else { self.y_range };
        let v_span = (v_hi - v_lo).max(1e-12);
        let to_y = |v: f64| -> f32 {
            let frac = ((v - v_lo) / v_span) as f32;
            rect.bottom() - frac.clamp(0.0, 1.0) * rect.height()
        };
        let stroke = Stroke::new(1.2, color);
        let mut mid_pts = Vec::with_capacity(self.buckets.len());
        let env_color = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 85);
        for b in &self.buckets {
            let px = rect.left() + ((b.t - t_min) / t_span) as f32 * rect.width();
            let (lo, hi) = if is_x {
                (b.x_min, b.x_max)
            } else {
                (b.y_min, b.y_max)
            };
            let y_lo = to_y(lo);
            let y_hi = to_y(hi);
            if (y_lo - y_hi).abs() > 1.0 {
                painter.line_segment(
                    [pos2(px, y_hi), pos2(px, y_lo)],
                    Stroke::new(1.0, env_color),
                );
            }
            mid_pts.push(pos2(px, 0.5 * (y_lo + y_hi)));
        }
        if mid_pts.len() >= 2 {
            painter.add(egui::Shape::line(mid_pts, stroke));
        }
    }
}
