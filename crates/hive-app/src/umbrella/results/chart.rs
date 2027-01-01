//! Two vertically aligned panels share the same CV axis with zoom, pan, and histogram overlays.
use super::{
    baseline::Baseline, chart_input, display, num, theme, tr, Bin, Results, ResultsInput, UiLang,
};
use crate::ui::glass;
use egui::{pos2, vec2, Align2, FontId, Painter, Pos2, Rect, Role, Sense, Shape, Stroke, Ui};

pub(super) struct Plot {
    pub(super) panel: Rect,
    pub(super) support_rect: Rect,
    pub(super) domain_min: f64,
    pub(super) domain_max: f64,
    pub(super) bin_width: f64,
    pub(super) x_min: f64,
    pub(super) x_max: f64,
    pub(super) low: f64,
    pub(super) high: f64,
    pub(super) count_base: f32,
    pub(super) max_count: u64,
    pub(super) painter: Painter,
}

#[derive(Clone, Copy)]
enum Trace {
    Wham,
    Mbar,
    Analytic,
}

impl Results {
    fn value(&self, b: &Bin, trace: Trace) -> Option<f64> {
        match (trace, self.probability) {
            (Trace::Wham, true) => b.probability,
            (Trace::Wham, false) => b.energy,
            (Trace::Mbar, true) if self.mbar => b.mbar_probability,
            (Trace::Mbar, false) if self.mbar => b.mbar,
            (Trace::Analytic, false) if self.analytic => b.analytic,
            _ => None,
        }
    }
    fn band(&self, b: &Bin) -> Option<(f64, f64)> {
        b.interval.filter(|_| self.band && !self.probability)
    }
    #[cfg(test)]
    pub(super) fn limits(&self, bins: &[Bin]) -> (f64, f64) {
        self.limits_in_range(bins, None, None)
    }
    pub(super) fn limits_in_range(
        &self,
        bins: &[Bin],
        x_range: Option<(f64, f64)>,
        baseline: Option<&Baseline>,
    ) -> (f64, f64) {
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        let in_x = |cv: f64| x_range.is_none_or(|(lo, hi)| cv >= lo && cv <= hi);
        for b in bins.iter().filter(|b| in_x(b.center)) {
            for trace in [Trace::Wham, Trace::Mbar, Trace::Analytic] {
                if let Some(v) = self.value(b, trace) {
                    low = low.min(v);
                    high = high.max(v);
                }
            }
            if let Some((a, z)) = self.band(b) {
                low = low.min(a);
                high = high.max(z);
            }
        }
        if self.show_baseline {
            if let Some(base) = baseline {
                for b in base.bins.iter().filter(|b| in_x(b.center)) {
                    let v = if self.probability {
                        b.probability
                    } else {
                        b.energy
                    };
                    if let Some(v) = v {
                        low = low.min(v);
                        high = high.max(v);
                    }
                }
            }
        }
        if !low.is_finite() || !high.is_finite() {
            return (0., 1.);
        }
        low = low.min(0.0);
        if (high - low).abs() <= 1e-12 || !(high - low).is_finite() {
            return (low.min(0.), low.max(0.) + 1.);
        }
        (low, high)
    }
}

impl Plot {
    pub(super) fn x_cv(&self, cv: f64) -> f32 {
        let t = (cv - self.x_min) / (self.x_max - self.x_min);
        self.panel.left() + self.panel.width() * (t as f32)
    }
    pub(super) fn cv_at(&self, px: f32) -> f64 {
        let t = ((px - self.panel.left()) / self.panel.width()).clamp(0., 1.) as f64;
        self.x_min + (self.x_max - self.x_min) * t
    }
    fn y(&self, v: f64) -> f32 {
        let t = (v - self.low) / (self.high - self.low);
        self.panel.bottom() - self.panel.height() * (t as f32)
    }
    pub(super) fn val_at(&self, py: f32) -> f64 {
        let t = ((self.panel.bottom() - py) / self.panel.height()).clamp(0., 1.) as f64;
        self.low + (self.high - self.low) * t
    }
    pub(super) fn dx_px(&self) -> f32 {
        ((self.bin_width / (self.x_max - self.x_min)) as f32 * self.panel.width()).max(1.)
    }
    pub(super) fn index_at(&self, px: f32, bins: &[Bin]) -> usize {
        let cv = self.cv_at(px);
        let pos = bins.partition_point(|b| b.center.total_cmp(&cv).is_lt());
        if pos == 0 {
            0
        } else if pos >= bins.len() {
            bins.len() - 1
        } else if (bins[pos].center - cv).abs() < (cv - bins[pos - 1].center).abs() {
            pos
        } else {
            pos - 1
        }
    }
    fn visible_bin_range(&self, bins: &[Bin]) -> (usize, usize) {
        let half = self.bin_width * 0.5;
        let start = bins
            .partition_point(|b| b.center + half < self.x_min)
            .min(bins.len().saturating_sub(1));
        let end = bins
            .partition_point(|b| b.center - half <= self.x_max)
            .saturating_sub(1)
            .max(start);
        (start, end)
    }
    fn label(&self, at: Pos2, align: Align2, text: impl ToString) {
        self.painter.text(
            at,
            align,
            text.to_string(),
            FontId::monospace(11.),
            theme::text_secondary(),
        );
    }
    fn axes(&self, unit: &str) {
        let p = &self.painter;
        for i in 0..=4 {
            let v = self.low + (self.high - self.low) * (i as f64 / 4.);
            let y = self.y(v);
            p.hline(self.panel.x_range(), y, Stroke::new(1., theme::wash(31)));
            self.label(
                pos2(self.panel.left() - 7., y),
                Align2::RIGHT_CENTER,
                tick(v),
            );
        }
        let ticks = (self.panel.width() / 85.).floor().clamp(2., 10.) as usize;
        for i in 0..=ticks {
            let t = i as f64 / ticks as f64;
            let x = self.panel.left() + self.panel.width() * t as f32;
            p.vline(
                x,
                self.panel.top()..=self.count_base,
                Stroke::new(1., theme::wash(12)),
            );
            let align = if i == ticks {
                Align2::RIGHT_TOP
            } else {
                Align2::CENTER_TOP
            };
            self.label(
                pos2(x, self.count_base + 5.),
                align,
                tick(self.x_min + (self.x_max - self.x_min) * t),
            );
        }
        let axis = if unit.is_empty() {
            "CV".into()
        } else {
            format!("CV / {unit}")
        };
        self.label(
            pos2(self.panel.center().x, self.count_base + 21.),
            Align2::CENTER_TOP,
            axis,
        );
        self.label(
            pos2(self.panel.left() - 7., self.count_base - 40.),
            Align2::RIGHT_CENTER,
            self.max_count,
        );
        self.label(
            pos2(self.panel.left() - 7., self.count_base - 15.),
            Align2::RIGHT_CENTER,
            "N",
        );
        p.hline(
            self.panel.x_range(),
            self.count_base,
            Stroke::new(1., theme::wash(72)),
        );
    }

    fn bands(&self, results: &Results, bins: &[Bin], vis: (usize, usize)) {
        let clip = self.painter.with_clip_rect(self.panel);
        let half = self.dx_px() * 0.5;
        for b in &bins[vis.0..=vis.1] {
            if b.count == 0 {
                continue;
            }
            if let Some((lo, hi)) = results.band(b) {
                let x = self.x_cv(b.center);
                let r = Rect::from_min_max(pos2(x - half, self.y(hi)), pos2(x + half, self.y(lo)));
                clip.rect_filled(r, 0., theme::plot_series(0).gamma_multiply(0.24));
            }
        }
    }

    fn support_aggregate(&self, bins: &[Bin], vis: (usize, usize)) {
        let clip = self.painter.with_clip_rect(self.support_rect);
        let half = (self.dx_px() * 0.42).max(0.5);
        for b in &bins[vis.0..=vis.1] {
            if b.count == 0 {
                continue;
            }
            let x = self.x_cv(b.center);
            let color = if b.windows <= 1 {
                theme::amber()
            } else {
                theme::text_secondary()
            };
            let h = 40. * b.count as f32 / self.max_count.max(1) as f32;
            let r = Rect::from_min_max(
                pos2(x - half, self.count_base - h.max(1.)),
                pos2(x + half, self.count_base),
            );
            clip.rect_filled(r, 0., color.gamma_multiply(0.72));
        }
    }

    fn curve(&self, results: &Results, bins: &[Bin], trace: Trace) {
        let clip = self.painter.with_clip_rect(self.panel);
        let (color, weight) = match trace {
            Trace::Wham => (theme::plot_series(0), 2.5),
            Trace::Mbar => (theme::plot_series(1), 1.8),
            Trace::Analytic => (theme::plot_series(2), 1.7),
        };
        let stroke = Stroke::new(weight, color);
        let dx = self.dx_px();
        let mut points = Vec::new();
        for i in 0..=bins.len() {
            if let Some(y) = bins.get(i).and_then(|b| results.value(b, trace)) {
                points.push(pos2(self.x_cv(bins[i].center), self.y(y)));
                continue;
            }
            if points.is_empty() {
                continue;
            }
            if points.len() == 1 || (dx >= 12. && matches!(trace, Trace::Wham)) {
                for point in &points {
                    clip.circle_filled(*point, 2.5, color);
                }
            }
            if points.len() > 1 {
                match trace {
                    Trace::Wham => {
                        clip.add(Shape::line(std::mem::take(&mut points), stroke));
                    }
                    Trace::Mbar => clip.extend(Shape::dashed_line(&points, stroke, 6., 5.)),
                    Trace::Analytic => clip.extend(Shape::dotted_line(&points, color, 7., 1.8)),
                }
            }
            points.clear();
        }
    }

    fn baseline_curve(&self, baseline: &Baseline, probability: bool) {
        let clip = self.painter.with_clip_rect(self.panel);
        let color = theme::plot_series(3);
        let stroke = Stroke::new(1.8, color);
        let mut points = Vec::new();
        for i in 0..=baseline.bins.len() {
            let val =
                baseline
                    .bins
                    .get(i)
                    .and_then(|b| if probability { b.probability } else { b.energy });
            if let Some(y) = val {
                points.push(pos2(self.x_cv(baseline.bins[i].center), self.y(y)));
                continue;
            }
            if points.len() == 1 {
                clip.circle_filled(points[0], 2.2, color);
            } else if points.len() > 1 {
                clip.extend(Shape::dashed_line(&points, stroke, 8., 4.));
            }
            points.clear();
        }
    }

    fn markers(&self, results: &Results, bins: &[Bin]) {
        let full_clip = self.painter.with_clip_rect(Rect::from_min_max(
            self.panel.min,
            pos2(self.panel.right(), self.count_base),
        ));
        let top = self.panel.top();
        let x = self.x_cv(bins[results.cursor].center);
        if let Some(i) = results.anchor.filter(|&i| i != results.cursor) {
            let ax = self.x_cv(bins[i].center);
            let line = [pos2(ax, top), pos2(ax, self.count_base)];
            full_clip.extend(Shape::dashed_line(
                &line,
                Stroke::new(1., theme::text_secondary()),
                3.,
                4.,
            ));
            if let Some(v) = results.value(&bins[i], Trace::Wham) {
                self.painter.with_clip_rect(self.panel).circle_stroke(
                    pos2(ax, self.y(v)),
                    5.,
                    Stroke::new(2., theme::text_primary()),
                );
            }
        }
        full_clip.vline(x, top..=self.count_base, Stroke::new(1.5, theme::accent()));
        if let Some(v) = results.value(&bins[results.cursor], Trace::Wham) {
            let center = pos2(x, self.y(v));
            let clip = self.painter.with_clip_rect(self.panel);
            clip.circle_filled(center, 7., theme::accent_dim());
            clip.circle_filled(center, 4.5, theme::plot_series(0));
            clip.circle_stroke(center, 5., Stroke::new(1.5, theme::strong()));
        }
    }
}

fn tick(v: f64) -> String {
    if v == 0. {
        "0".into()
    } else if (0.01..10_000.).contains(&v.abs()) {
        format!("{v:.3}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    } else {
        format!("{v:.2e}")
    }
}

fn build_plot(
    ui: &Ui,
    r: Rect,
    results: &Results,
    input: &ResultsInput<'_>,
    bins: &[Bin],
) -> (Plot, (usize, usize), bool) {
    let domain_min = num(&input.profile["min"]).unwrap_or_else(|| bins[0].center);
    let domain_max = num(&input.profile["max"]).unwrap_or_else(|| bins[bins.len() - 1].center);
    let bin_width = num(&input.profile["bin_width"])
        .unwrap_or_else(|| ((domain_max - domain_min) / bins.len().max(1) as f64).max(1e-9));
    let (x_min, x_max) = results
        .zoom_x
        .map(|(lo, hi)| {
            let lo = lo.clamp(domain_min, domain_max);
            let hi = hi.clamp(domain_min, domain_max);
            if hi - lo >= bin_width {
                (lo, hi)
            } else {
                (domain_min, domain_max)
            }
        })
        .unwrap_or((domain_min, domain_max));
    let (low, high) = results
        .zoom_y
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite() && hi - lo > 1e-9)
        .unwrap_or_else(|| results.limits_in_range(bins, Some((x_min, x_max)), input.baseline));
    let panel = Rect::from_min_max(r.min + vec2(60., 13.), r.max - vec2(10., 96.));
    let count_base = r.bottom() - 38.;
    let support_rect = Rect::from_min_max(
        pos2(panel.left(), count_base - 44.),
        pos2(panel.right(), count_base),
    );
    let mut plot = Plot {
        panel,
        support_rect,
        domain_min,
        domain_max,
        bin_width,
        x_min,
        x_max,
        low,
        high,
        count_base,
        max_count: 1,
        painter: ui.painter_at(r),
    };
    let vis = plot.visible_bin_range(bins);
    let show_win_hists = results.window_histograms && !input.histograms.is_empty();
    plot.max_count = if show_win_hists {
        input
            .histograms
            .iter()
            .flat_map(|h| h.counts.get(vis.0..=vis.1).unwrap_or_default())
            .copied()
            .max()
            .unwrap_or(1) as u64
    } else {
        bins[vis.0..=vis.1]
            .iter()
            .map(|b| b.count)
            .max()
            .unwrap_or(1)
    };
    (plot, vis, show_win_hists)
}

fn chart_label(lang: UiLang, probability: bool) -> &'static str {
    if probability {
        tr(
            lang,
            "WHAM probability profile",
            "WHAM 概率分布曲线",
            "Profil de probabilité WHAM",
            "WHAM-Wahrscheinlichkeitsprofil",
            "Профіль імовірності WHAM",
        )
    } else {
        tr(
            lang,
            "WHAM free-energy profile",
            "WHAM 自由能曲线",
            "Profil d’énergie libre WHAM",
            "WHAM-Freie-Energie-Profil",
            "Профіль вільної енергії WHAM",
        )
    }
}

pub(super) fn show(
    ui: &mut Ui,
    lang: UiLang,
    results: &mut Results,
    input: &ResultsInput<'_>,
    bins: &[Bin],
    unit: &str,
) {
    let width = ui.available_width().max(130.);
    let height = (width * 0.34).clamp(230., 307.);
    let (r, response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    glass::a11y_label(
        &response,
        Role::Canvas,
        chart_label(lang, results.probability),
    );
    if !ui.is_rect_visible(r) {
        return;
    }
    let (plot, vis, show_win_hists) = build_plot(ui, r, results, input, bins);
    let response = response.on_hover_cursor(egui::CursorIcon::Crosshair);
    chart_input::handle_interaction(ui, &response, &plot, results, bins, vis);
    let inspect = response
        .hover_pos()
        .filter(|_| !response.has_focus())
        .map_or(results.cursor, |pos| plot.index_at(pos.x, bins));
    let b = bins[inspect];
    let readout = format!(
        "CV   {} {unit}\nF     {} kBT\nP     {}\nN     {}",
        display(Some(b.center)),
        display(b.energy),
        display(b.probability),
        b.count
    );
    glass::accessible_popover_text(ui, &response, &readout);
    let live = if response.has_focus() {
        readout.as_str()
    } else {
        ""
    };
    glass::a11y_live_status(ui, response.id.with("live_status"), live);
    plot.axes(unit);
    plot.bands(results, bins, vis);
    if show_win_hists {
        chart_input::support_windows(&plot, results, input.profile, bins, input.histograms, vis);
    } else {
        plot.support_aggregate(bins, vis);
    }
    if results.show_baseline {
        if let Some(base) = input.baseline {
            plot.baseline_curve(base, results.probability);
        }
    }
    plot.curve(results, bins, Trace::Wham);
    if results.mbar {
        plot.curve(results, bins, Trace::Mbar);
    }
    if results.analytic && !results.probability {
        plot.curve(results, bins, Trace::Analytic);
    }
    plot.markers(results, bins);
    if let (Some(start), Some(curr)) = (results.drag_start, response.interact_pointer_pos()) {
        if (curr.x - start.x).abs() >= 6.0 {
            let drag_rect = Rect::from_two_pos(start, curr).intersect(plot.panel);
            plot.painter.rect_filled(drag_rect, 0., theme::brush_fill());
            plot.painter.rect_stroke(
                drag_rect,
                0.,
                Stroke::new(1., theme::accent()),
                egui::StrokeKind::Inside,
            );
        }
    }
}
