use super::dynamics::{Frame, LINKS};
use crate::ui::i18n::{Msg, UiLang};
use egui::{Align2, Color32, FontId, Pos2, Sense, Stroke, Ui, Vec2};

pub(super) struct View {
    pub(super) yaw: f32,
    pub(super) elevation: f32,
    pub(super) zoom: f32,
    pub(super) hydrogen: bool,
    pub(super) forces: bool,
}

impl View {
    pub(super) fn new() -> Self {
        Self {
            yaw: -0.27,
            elevation: 0.54,
            zoom: 1.,
            hydrogen: true,
            forces: false,
        }
    }

    pub(super) fn scene(&mut self, ui: &mut Ui, fr: &Frame, h: f32, lang: UiLang) {
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::drag());
        if response.dragged() {
            let d = response.drag_delta();
            self.yaw += d.x * 0.008;
            self.elevation = (self.elevation + d.y * 0.008).clamp(-1.57, 1.57);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.55, 2.5);
        }
        let paint = ui.painter_at(rect);
        paint.rect_filled(rect, 9., Color32::from_rgb(10, 24, 43));
        let scale = (rect.width() / 6.2).min((rect.height() - 34.) / 5.2) * self.zoom;
        let (sy, cy) = self.yaw.sin_cos();
        let (se, ce) = self.elevation.sin_cos();
        let project = |xyz: [f64; 3]| {
            let [a, b, c] = xyz.map(|v| v as f32);
            let u = a * cy + b * sy;
            let v = b * cy - a * sy;
            (Vec2::new(u, -(v * se + c * ce)) * scale, c * se - v * ce)
        };
        let px = fr.x.map(|v| {
            let (p, z) = project(v);
            (rect.center() + p, z)
        });
        let mut shapes = Vec::with_capacity(170);
        for (a, b) in LINKS {
            if !self.hydrogen && b >= 6 {
                continue;
            }
            let ((p, z), (q, w)) = (px[a], px[b]);
            let line = q - p;
            let width = if b < 6 { 0.21 } else { 0.14 };
            for k in 0..8 {
                let t = k as f32 / 8.;
                let seg = [p + line * t, p + line * (t + 0.13)];
                let mut layers = Vec::with_capacity(8);
                for level in 0..8 {
                    let light = level as f32 / 8.;
                    let channels = if b < 6 {
                        [45. + 90. * light, 82. + 103. * light, 135. + 107. * light]
                    } else {
                        [102. + 107. * light, 133. + 99. * light, 163. + 91. * light]
                    };
                    let [r, g, b] = channels.map(|v| v as u8);
                    let delta = line.normalized().rot90() * scale * width * 0.18 * light;
                    layers.push(egui::Shape::line_segment(
                        [seg[0] + delta, seg[1] + delta],
                        Stroke::new(scale * width * (1. - light), Color32::from_rgb(r, g, b)),
                    ));
                }
                shapes.push((z + (w - z) * (t + 0.0625), egui::Shape::Vec(layers)));
            }
        }
        for (i, &(p, z)) in px.iter().enumerate() {
            if !self.hydrogen && i >= 6 {
                continue;
            }
            let r = if i < 6 { 0.408 } else { 0.253 };
            let sphere = atom_shapes(p, i, scale, r);
            shapes.push((z + r * 0.94, egui::Shape::Vec(sphere)));
        }
        shapes.sort_by(|a, b| a.0.total_cmp(&b.0));
        paint.extend(shapes.into_iter().map(|s| s.1));
        if self.forces {
            for (i, &(p, _)) in px.iter().enumerate() {
                if self.hydrogen || i < 6 {
                    let vec = project(fr.f[i]).0 * 0.24;
                    if vec.length() > 2. {
                        paint.arrow(p, vec, Stroke::new(2., Color32::from_rgb(255, 187, 87)));
                    }
                }
            }
        }
        let fg = Color32::from_rgb(189, 215, 240);
        paint.text(
            rect.left_top() + Vec2::splat(15.),
            Align2::LEFT_TOP,
            "NVE   /   0.5 fs   /   PBE · def2-SVP",
            FontId::monospace(14.),
            fg,
        );
        paint.text(
            rect.left_bottom() + Vec2::new(15., -14.),
            Align2::LEFT_BOTTOM,
            lang.tr(Msg::DeepmdDrag),
            FontId::proportional(14.),
            fg,
        );
    }
}

fn atom_shapes(p: Pos2, i: usize, scale: f32, r: f32) -> Vec<egui::Shape> {
    let mut sphere = vec![];
    for k in 0..28 {
        let t = k as f32 / 28.;
        let color = if i < 6 {
            [36. + 65. * t, 78. + 106. * t, 151. + 102. * t]
        } else {
            [143. + 113. * t, 173. + 83. * t, 204. + 52. * t]
        };
        let [red, green, blue] = color.map(|v| v as u8);
        sphere.push(egui::Shape::circle_filled(
            p - Vec2::new(0.32, 0.48) * scale * r * t,
            scale * r * (1. - t),
            Color32::from_rgb(red, green, blue),
        ));
    }
    sphere.push(egui::Shape::circle_filled(
        p - Vec2::new(0.26, 0.40) * scale * r,
        scale * r * 0.11,
        Color32::from_white_alpha(180),
    ));
    sphere
}
