pub(super) mod contours;
mod render;
mod toolbar;
pub(super) mod viewport;

use super::{theme, tr, Settings, Study, UiLang};
use contours::{compute_contours, ContourSegment};
use egui::{vec2, Color32, Key, Modifiers, Rect, Sense, TextureHandle, Ui};
use hive_analytics::landscape::{Region, Surface};
use render::{
    bin_bounds, cell_value, colour, diverging_colour, draw_contours, legend, marginals_and_slices,
    outline_region, outlined, value,
};
use viewport::{drag_interval, Viewport};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum Quantity {
    #[default]
    Energy,
    Mass,
    Count,
    Support,
    SplitDiff,
}

impl Quantity {
    pub(super) fn symbol(self) -> &'static str {
        match self {
            Self::Energy => "F / kBT",
            Self::Mass => "P",
            Self::Count => "N",
            Self::Support => "ESS",
            Self::SplitDiff => "ΔP",
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum TraceMode {
    Marginals,
    Slices,
    #[default]
    Both,
}

pub(super) struct Map {
    mode: Quantity,
    trace_mode: TraceMode,
    texture: Option<TextureHandle>,
    contours: Option<Vec<ContourSegment>>,
    show_contours: bool,
    contour_levels: usize,
    use_f_max: bool,
    f_max: f64,
    maximum: f64,
    viewport: Viewport,
    select: usize,
    cursor: Option<(usize, usize)>,
    origin: Option<(usize, usize)>,
}

impl Default for Map {
    fn default() -> Self {
        Self {
            mode: Quantity::Energy,
            trace_mode: TraceMode::Both,
            texture: None,
            contours: None,
            show_contours: false,
            contour_levels: 8,
            use_f_max: false,
            f_max: 6.0,
            maximum: 0.0,
            viewport: Viewport::default(),
            select: 0,
            cursor: None,
            origin: None,
        }
    }
}

fn axis_unit(meta: &serde_json::Value, key: &str) -> &'static str {
    match meta[key]["unit"].as_str() {
        Some("deg") => "°",
        Some("rad") => " rad",
        Some("nm") => " nm",
        Some("angstrom") => " Å",
        _ => "",
    }
}

impl Map {
    pub fn invalidate(&mut self) {
        self.texture = None;
        self.contours = None;
        self.cursor = None;
        self.origin = None;
    }

    pub fn cursor(&self) -> Option<(usize, usize)> {
        self.cursor
    }

    fn effective_energy_cap(&self) -> f64 {
        if self.use_f_max && self.f_max.is_finite() && self.f_max > 0.0 {
            self.f_max
        } else {
            self.maximum
        }
    }

    fn prepare(&mut self, ui: &Ui, s: &Surface) {
        if self.texture.is_none() {
            let pixels = if self.mode == Quantity::SplitDiff {
                let halves = s
                    .half1_probability
                    .as_deref()
                    .zip(s.half2_probability.as_deref());
                let max_abs = halves
                    .map(|(h1, h2)| {
                        h1.iter()
                            .zip(h2)
                            .map(|(a, b)| (b - a).abs())
                            .fold(0.0_f64, f64::max)
                    })
                    .unwrap_or(0.0);
                self.maximum = max_abs;
                let peak = max_abs.max(f64::MIN_POSITIVE);
                let nx = s.x.bins;
                let ny = s.y.bins;
                let mut px = Vec::with_capacity(nx * ny);
                for j in (0..ny).rev() {
                    let row = j * nx;
                    for i in 0..nx {
                        let k = row + i;
                        let col = match halves {
                            Some((h1, h2)) if h1[k] > 0.0 || h2[k] > 0.0 => {
                                diverging_colour((h2[k] - h1[k]) / peak)
                            }
                            _ => Color32::from_rgb(109, 111, 121),
                        };
                        px.push(col);
                    }
                }
                px
            } else {
                self.maximum = s
                    .cells
                    .iter()
                    .filter_map(|c| cell_value(self.mode, c))
                    .fold(0., f64::max);
                let scale = if self.mode == Quantity::Energy {
                    self.effective_energy_cap().max(f64::MIN_POSITIVE)
                } else {
                    self.maximum.max(f64::MIN_POSITIVE)
                };
                s.cells
                    .chunks_exact(s.x.bins)
                    .rev()
                    .flatten()
                    .map(|c| {
                        cell_value(self.mode, c).map_or(Color32::from_rgb(109, 111, 121), |v| {
                            let t = (v / scale).clamp(0.0, 1.0);
                            colour(if self.mode == Quantity::Energy {
                                1. - t
                            } else {
                                t
                            })
                        })
                    })
                    .collect()
            };
            self.texture = Some(ui.ctx().load_texture(
                "landscape-values",
                egui::ColorImage::new([s.x.bins, s.y.bins], pixels),
                egui::TextureOptions::NEAREST,
            ));
        }

        if self.show_contours && self.contours.is_none() {
            let max_f = if self.use_f_max && self.f_max.is_finite() && self.f_max > 0.0 {
                self.f_max
            } else {
                s.cells
                    .iter()
                    .filter_map(|c| c.free_energy_kbt)
                    .fold(0.0_f64, f64::max)
            };
            self.contours = Some(compute_contours(s, max_f, self.contour_levels));
        }
    }

    fn handle_keyboard(&mut self, ui: &Ui, resp: &egui::Response, s: &Surface) {
        let active = resp.hovered() || resp.has_focus();
        if !active || ui.ctx().text_edit_focused() {
            return;
        }
        let step = ui.ctx().input_mut(|i| {
            if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
                Some((1isize, 0isize))
            } else if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
                Some((-1, 0))
            } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                Some((0, 1))
            } else if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                Some((0, -1))
            } else {
                None
            }
        });
        if let Some((dx, dy)) = step {
            let (x, y) = self.cursor.unwrap_or((0, 0));
            let advance = |i: usize, d: isize, n: usize, periodic: bool| -> usize {
                let next = i as isize + d;
                if periodic {
                    next.rem_euclid(n as isize) as usize
                } else {
                    next.clamp(0, n as isize - 1) as usize
                }
            };
            self.cursor = Some((
                advance(x, dx, s.x.bins, s.x.periodic),
                advance(y, dy, s.y.bins, s.y.periodic),
            ));
        }
    }

    fn pointer(
        &mut self,
        resp: &egui::Response,
        r: Rect,
        s: &Surface,
        draft: &mut Settings,
        edit: bool,
    ) {
        let max_zoom = (s.x.bins.max(s.y.bins) as f32 / 4.0).clamp(4.0, 64.0);

        // Scroll-wheel zoom around pointer position inside the plot rect.
        if let Some(hover) = resp.hover_pos().filter(|p| r.contains(*p)) {
            let scroll = resp.ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll * 0.0025).clamp(0.5, 2.0);
                let su = (hover.x - r.left()) / r.width().max(1.0);
                let sv = (r.bottom() - hover.y) / r.height().max(1.0);
                self.viewport.zoom_at(su, sv, factor, max_zoom);
            }
        }
        if resp.double_clicked() {
            self.viewport.reset();
        }

        // Pan on drag when in Inspect mode (or middle mouse button in any mode).
        let pan_drag = (self.select == 0 && resp.dragged_by(egui::PointerButton::Primary))
            || resp.dragged_by(egui::PointerButton::Middle);
        if pan_drag && self.viewport.is_zoomed() {
            let delta = resp.drag_delta();
            if delta.length_sq() > 0.0 {
                let dsu = -delta.x / r.width().max(1.0);
                let dsv = delta.y / r.height().max(1.0);
                self.viewport.pan(dsu, dsv);
            }
        }

        // Passive pointer hover updates cursor when not actively drawing a region.
        if self.origin.is_none() {
            if let Some(hover) = resp.hover_pos().filter(|p| r.contains(*p)) {
                self.cursor = Some(self.viewport.screen_to_bin(r, hover, s, false));
            }
        }

        // Region drag start / update / stop with periodic seam wrapping.
        if edit && self.select != 0 && resp.drag_started_by(egui::PointerButton::Primary) {
            self.origin = resp
                .ctx
                .input(|i| i.pointer.press_origin())
                .filter(|&p| r.contains(p))
                .map(|p| self.viewport.screen_to_bin(r, p, s, false));
        }
        if let Some(p) = resp
            .interact_pointer_pos()
            .filter(|p| r.contains(*p) || self.origin.is_some())
        {
            let wrap = edit && self.select != 0;
            let (x, y) = self.viewport.screen_to_bin(r, p, s, wrap);
            self.cursor = Some((x, y));
            if edit && self.select != 0 && (resp.dragged() || resp.clicked()) {
                let (ox, oy) = self.origin.unwrap_or((x, y));
                let (x_start, x_end) = drag_interval(ox, x, s.x.bins, s.x.periodic);
                let (y_start, y_end) = drag_interval(oy, y, s.y.bins, s.y.periodic);
                let region = Region {
                    x_start,
                    x_end,
                    y_start,
                    y_end,
                };
                if self.select == 1 {
                    draft.a = region;
                } else {
                    draft.b = region;
                }
            }
        }
        if resp.drag_stopped() {
            self.origin = None;
        }
    }

    fn inspect(&mut self, ui: &mut Ui, study: &Study, areas: &Settings) {
        let s = &study.surface;
        let (x, y) = self.cursor.get_or_insert_with(|| {
            let k = s
                .cells
                .iter()
                .position(|c| c.free_energy_kbt == Some(0.))
                .unwrap_or(0);
            (k % s.x.bins, k / s.x.bins)
        });
        *x = (*x).min(s.x.bins - 1);
        *y = (*y).min(s.y.bins - 1);
        let (ix, iy) = (*x, *y);
        let ux = axis_unit(&study.data.metadata, "x");
        let uy = axis_unit(&study.data.metadata, "y");
        let tag = if areas.compare {
            if areas.a.contains(ix, iy) {
                " · A"
            } else if areas.b.contains(ix, iy) {
                " · B"
            } else {
                ""
            }
        } else {
            ""
        };
        ui.horizontal_wrapped(|ui| {
            let id = ui.label("X").id;
            ui.add(egui::DragValue::new(x).range(0..=s.x.bins - 1))
                .labelled_by(id);
            ui.label(format!("{}{ux}", value(s.x.center(*x))));
            let id = ui.label("Y").id;
            ui.add(egui::DragValue::new(y).range(0..=s.y.bins - 1))
                .labelled_by(id);
            ui.label(format!("{}{uy}{tag}", value(s.y.center(*y))));
        });
        let (ix, iy) = (*x, *y);
        ui.small(format!(
            "{}{ux} × {}{uy}",
            bin_bounds(s.x, ix),
            bin_bounds(s.y, iy)
        ));
        let k = iy * s.x.bins + ix;
        let c = &s.cells[k];
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!(
                "F  {} kBT",
                c.free_energy_kbt.map_or("—".into(), value)
            ));
            ui.label(format!(
                "P  {}   N  {}   ESS  {}",
                value(c.probability),
                c.count,
                value(c.kish_ess)
            ));
            ui.weak(format!(
                "Px {} · Py {}",
                value(s.marginal_x[ix].probability),
                value(s.marginal_y[iy].probability),
            ));
            if let (Some(h1), Some(h2)) = (&s.half1_probability, &s.half2_probability) {
                ui.weak(format!("ΔP {:+.2e}", h2[k] - h1[k]));
            }
        });
    }

    pub fn draw(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        study: &Study,
        draft: &mut Settings,
        edit: bool,
    ) {
        let s = &study.surface;
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.toolbar(ui, l, s, draft, edit);
            self.prepare(ui, s);
            let w = ui.available_width().min(770.);
            let h = (w * 0.86).clamp(260., 580.);
            let (outer, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click_and_drag());
            let r = Rect::from_min_max(outer.min + vec2(55., 44.), outer.max - vec2(45., 56.));
            if let Some(tex) = &self.texture {
                ui.painter()
                    .image(tex.id(), r, self.viewport.uv_rect(), Color32::WHITE);
            }
            if self.show_contours {
                if let Some(segs) = &self.contours {
                    draw_contours(ui, r, self.viewport, segs);
                }
            }
            self.pointer(&resp, r, s, draft, edit);
            self.handle_keyboard(ui, &resp, s);
            marginals_and_slices(ui, s, r, self.viewport, self.cursor, self.trace_mode);
            let areas = if edit { &*draft } else { &study.settings };
            if areas.compare {
                outline_region(
                    ui,
                    r,
                    self.viewport,
                    s,
                    areas.a,
                    "A",
                    Color32::from_rgb(117, 237, 255),
                );
                outline_region(
                    ui,
                    r,
                    self.viewport,
                    s,
                    areas.b,
                    "B",
                    Color32::from_rgb(255, 172, 96),
                );
            }
            if let Some((x, y)) = self.cursor {
                let inv_nx = 1.0 / s.x.bins as f32;
                let inv_ny = 1.0 / s.y.bins as f32;
                let tl = self
                    .viewport
                    .uv_to_screen(r, x as f32 * inv_nx, (y + 1) as f32 * inv_ny);
                let br = self
                    .viewport
                    .uv_to_screen(r, (x + 1) as f32 * inv_nx, y as f32 * inv_ny);
                let cell_rect = Rect::from_min_max(tl, br);
                if cell_rect.intersects(r) {
                    let center = cell_rect.center();
                    let size = cell_rect.size().max(vec2(4., 4.));
                    outlined(
                        &ui.painter().with_clip_rect(r),
                        Rect::from_center_size(center, size),
                        Color32::WHITE,
                    );
                }
            }
            let capped = self.mode == Quantity::Energy
                && self.use_f_max
                && self.f_max > 0.0
                && self.f_max < self.maximum;
            let scale_max = if self.mode == Quantity::Energy {
                self.effective_energy_cap()
            } else {
                self.maximum
            };
            legend(ui, outer, self.mode, scale_max, capped);
            self.inspect(ui, study, areas);
            ui.weak(tr(
                l,
                "Hover or use arrow keys to inspect. Scroll to zoom, drag to pan. Cyan = marginal, amber = 1D slice.",
                "悬停或用方向键查看，滚轮缩放、拖拽平移。青色为边际概率，琥珀色为一维切片。",
                "Survoler ou flèches pour inspecter. Molette pour zoomer. Cyan = marginale, ambre = coupe 1D.",
                "Zeiger oder Pfeiltasten zum Prüfen. Scrollen zoomt. Cyan = Rand, Bernstein = 1D-Schnitt.",
                "Наведіть або стрілки для огляду. Коліщатко — зум. Блакитний = маргіналь, бурштиновий = 1D-зріз.",
            ));
        });
    }
}
