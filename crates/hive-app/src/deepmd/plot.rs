use super::dynamics::{chair, Frame};
use crate::ui::{
    glass,
    i18n::{Msg, UiLang},
    theme::{accent, amber},
};
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

pub(super) const CHAIR_GUARDRAIL: (f64, f64) = (0.30, 0.88);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Observable {
    #[default]
    MeanCc,
    DeltaTotalMev,
    InternalK,
    Chair,
    PotentialEv,
}

impl Observable {
    pub(super) const ALL: [Self; 5] = [
        Self::MeanCc,
        Self::DeltaTotalMev,
        Self::InternalK,
        Self::Chair,
        Self::PotentialEv,
    ];

    pub(super) fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::MeanCc => lang.tr(Msg::DeepmdCc),
            Self::DeltaTotalMev => lang.tr(Msg::DeepmdDelta),
            Self::InternalK => lang.tr(Msg::DeepmdTemp),
            Self::Chair => lang.tr(Msg::DeepmdChair),
            Self::PotentialEv => lang.tr(Msg::DeepmdPotential),
        }
    }

    pub(super) fn value(self, frame: &Frame, first: &Frame) -> f64 {
        match self {
            Self::MeanCc => frame.mean_cc(),
            Self::DeltaTotalMev => 1000. * (frame.total() - first.total()),
            Self::InternalK => frame.temperature(),
            Self::Chair => chair(&frame.x),
            Self::PotentialEv => frame.potential,
        }
    }

    pub(super) fn format_value(self, v: f64) -> String {
        match self {
            Self::MeanCc => format!("{v:.4} Å"),
            Self::DeltaTotalMev => format!("{v:+.3} meV"),
            Self::InternalK => format!("{v:.1} K"),
            Self::Chair => format!("{v:.3}"),
            Self::PotentialEv => format!("{v:.4} eV"),
        }
    }

    pub(super) fn format_tick(self, v: f64) -> String {
        match self {
            Self::MeanCc => format!("{v:.2}"),
            Self::DeltaTotalMev => format!("{v:+.1}"),
            Self::InternalK => format!("{v:.0}"),
            Self::Chair => format!("{v:.2}"),
            Self::PotentialEv => format!("{v:.2}"),
        }
    }

    pub(super) fn guardrail(self) -> Option<(f64, f64)> {
        match self {
            Self::Chair => Some(CHAIR_GUARDRAIL),
            _ => None,
        }
    }

    fn min_span(self) -> f64 {
        match self {
            Self::MeanCc => 0.04,
            Self::DeltaTotalMev => 0.2,
            Self::InternalK => 10.0,
            Self::Chair => 0.1,
            Self::PotentialEv => 0.05,
        }
    }
}

pub(super) fn y_bounds(values: &[f64], observable: Observable) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    if let Some((g_lo, g_hi)) = observable.guardrail() {
        lo = lo.min(g_lo);
        hi = hi.max(g_hi);
    }
    let span = (hi - lo).max(observable.min_span());
    let pad = span * 0.12;
    let center = 0.5 * (lo + hi);
    let half = 0.5 * span + pad;
    (center - half, center + half)
}

pub(super) fn frame_index_at_x(px: f32, rect: Rect, frame_count: usize) -> usize {
    if frame_count <= 1 || rect.width() <= 0.0 {
        return 0;
    }
    let end = frame_count - 1;
    let x_max = end.max(100) as f32;
    let t = ((px - rect.left()) / rect.width()).clamp(0.0, 1.0);
    ((t * x_max).round() as usize).min(end)
}

pub(super) struct PlotOutcome {
    pub(super) seeked: bool,
}

struct PlotGeometry {
    space: Rect,
    rect: Rect,
    x_max: f32,
    y_min: f64,
    y_max: f64,
}

impl PlotGeometry {
    fn x_of(&self, step: usize) -> f32 {
        self.rect.left() + self.rect.width() * (step as f32 / self.x_max)
    }

    fn y_of(&self, value: f64) -> f32 {
        let span = (self.y_max - self.y_min).max(1e-9);
        self.rect.bottom() - self.rect.height() * ((value - self.y_min) / span) as f32
    }
}

fn draw_guardrail(painter: &egui::Painter, geo: &PlotGeometry, observable: Observable) {
    let Some((g_lo, g_hi)) = observable.guardrail() else {
        return;
    };
    let top = geo.y_of(g_hi).clamp(geo.rect.top(), geo.rect.bottom());
    let bot = geo.y_of(g_lo).clamp(geo.rect.top(), geo.rect.bottom());
    let band = Rect::from_min_max(
        Pos2::new(geo.rect.left(), top),
        Pos2::new(geo.rect.right(), bot),
    );
    let band_color = Color32::from_rgba_unmultiplied(64, 188, 128, 32);
    let border_color = Color32::from_rgba_unmultiplied(64, 188, 128, 140);
    painter.rect_filled(band, 0., band_color);
    painter.hline(geo.rect.x_range(), top, Stroke::new(1., border_color));
    painter.hline(geo.rect.x_range(), bot, Stroke::new(1., border_color));
    painter.text(
        Pos2::new(geo.rect.left() + 4., top + 2.),
        Align2::LEFT_TOP,
        format!("guardrail {g_lo:.2}..={g_hi:.2}"),
        FontId::monospace(10.),
        Color32::from_rgba_unmultiplied(92, 210, 150, 210),
    );
}

fn draw_axes(painter: &egui::Painter, ui: &Ui, geo: &PlotGeometry, observable: Observable) {
    let y_mid = 0.5 * (geo.y_min + geo.y_max);
    for level in [geo.y_min, y_mid, geo.y_max] {
        let py = geo.y_of(level);
        painter.hline(
            geo.rect.x_range(),
            py,
            Stroke::new(1., ui.visuals().weak_text_color().gamma_multiply(0.3)),
        );
        painter.text(
            Pos2::new(geo.space.right() - 4., py),
            Align2::RIGHT_CENTER,
            observable.format_tick(level),
            FontId::monospace(11.),
            ui.visuals().text_color(),
        );
    }
    for (t, pos, align) in [
        (0., geo.rect.left(), Align2::LEFT_BOTTOM),
        (geo.x_max / 4., geo.rect.center().x, Align2::CENTER_BOTTOM),
        (geo.x_max / 2., geo.rect.right(), Align2::RIGHT_BOTTOM),
    ] {
        painter.text(
            Pos2::new(pos, geo.space.bottom()),
            align,
            format!("{t:.1} fs"),
            FontId::monospace(11.),
            ui.visuals().text_color(),
        );
    }
}

fn draw_hover_overlay(
    painter: &egui::Painter,
    ui: &Ui,
    geo: &PlotGeometry,
    observable: Observable,
    frame: &Frame,
    value: f64,
) {
    let hx = geo.x_of(frame.step);
    let hy = geo.y_of(value);
    painter.vline(
        hx,
        geo.rect.y_range(),
        Stroke::new(1., ui.visuals().text_color().gamma_multiply(0.45)),
    );
    painter.circle_stroke(
        Pos2::new(hx, hy),
        5.5,
        Stroke::new(1.5, ui.visuals().text_color()),
    );
    painter.text(
        Pos2::new(geo.rect.right(), geo.space.top() + 1.),
        Align2::RIGHT_TOP,
        format!(
            "#{step}  {t:.1} fs  {val}",
            step = frame.step,
            t = frame.time(),
            val = observable.format_value(value),
        ),
        FontId::monospace(11.),
        ui.visuals().strong_text_color(),
    );
}

pub(super) fn show_plot(
    ui: &mut Ui,
    lang: UiLang,
    frames: &[Frame],
    cursor: &mut usize,
    observable: &mut Observable,
) -> PlotOutcome {
    let first = &frames[0];
    let end = frames.len() - 1;
    let space_width = ui.available_width();

    ui.horizontal_wrapped(|ui| {
        for opt in Observable::ALL {
            ui.selectable_value(observable, opt, opt.label(lang));
        }
    });

    let values: Vec<f64> = frames.iter().map(|f| observable.value(f, first)).collect();
    let (y_min, y_max) = y_bounds(&values, *observable);
    let (space, response) =
        ui.allocate_exact_size(Vec2::new(space_width, 108.), Sense::click_and_drag());
    let painter = ui.painter_at(space);
    let mut rect = space;
    rect.max.x -= 64.;
    rect.max.y -= 18.;
    rect.min.y += 16.;

    let geo = PlotGeometry {
        space,
        rect,
        x_max: end.max(100) as f32,
        y_min,
        y_max,
    };

    let mut hovered_idx = None;
    let mut seeked = false;
    if let Some(pos) = response.interact_pointer_pos() {
        let idx = frame_index_at_x(pos.x, rect, frames.len());
        if response.clicked() || response.dragged() {
            *cursor = idx;
            seeked = true;
        }
        hovered_idx = Some(idx);
    } else if response.hovered() {
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            hovered_idx = Some(frame_index_at_x(pos.x, rect, frames.len()));
        }
    }

    draw_guardrail(&painter, &geo, *observable);
    draw_axes(&painter, ui, &geo, *observable);

    if end > 0 {
        let points = frames
            .iter()
            .zip(&values)
            .map(|(p, &v)| Pos2::new(geo.x_of(p.step), geo.y_of(v)))
            .collect();
        painter.add(egui::Shape::line(points, Stroke::new(1.6, accent())));
    }

    if let Some(hi) = hovered_idx {
        draw_hover_overlay(&painter, ui, &geo, *observable, &frames[hi], values[hi]);
    }

    let cur = &frames[*cursor];
    glass::a11y_label(
        &response,
        egui::Role::Canvas,
        format!(
            "{} ({}, {:.1} fs)",
            observable.label(lang),
            observable.format_value(values[*cursor]),
            cur.time()
        ),
    );
    glass::paint_focus_ring_rect(&painter, &response, space.shrink(2.0), 4.0);
    painter.circle_filled(
        Pos2::new(geo.x_of(cur.step), geo.y_of(values[*cursor])),
        4.,
        amber(),
    );

    PlotOutcome { seeked }
}
