use egui::{pos2, Pos2, Rect};

/// Normalized [0, 1]^2 viewport into the 2D landscape grid.
/// `u` runs left-to-right along X; `v` runs bottom-to-top along Y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Viewport {
    pub u0: f32,
    pub u1: f32,
    pub v0: f32,
    pub v1: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            u0: 0.0,
            u1: 1.0,
            v0: 0.0,
            v1: 1.0,
        }
    }
}

impl Viewport {
    pub fn is_zoomed(self) -> bool {
        (self.u0 > 1e-5) || (self.u1 < 1.0 - 1e-5) || (self.v0 > 1e-5) || (self.v1 < 1.0 - 1e-5)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn span_u(self) -> f32 {
        (self.u1 - self.u0).max(1e-5)
    }

    pub fn span_v(self) -> f32 {
        (self.v1 - self.v0).max(1e-5)
    }

    /// Texture UV rectangle for egui::Painter::image (texture row 0 is top = v = 1).
    pub fn uv_rect(self) -> Rect {
        Rect::from_min_max(pos2(self.u0, 1.0 - self.v1), pos2(self.u1, 1.0 - self.v0))
    }

    pub fn uv_to_screen(self, r: Rect, u: f32, v: f32) -> Pos2 {
        let su = (u - self.u0) / self.span_u();
        let sv = (v - self.v0) / self.span_v();
        pos2(r.left() + su * r.width(), r.bottom() - sv * r.height())
    }

    pub fn screen_to_uv(self, r: Rect, p: Pos2) -> (f32, f32) {
        let su = (p.x - r.left()) / r.width().max(1.0);
        let sv = (r.bottom() - p.y) / r.height().max(1.0);
        (self.u0 + su * self.span_u(), self.v0 + sv * self.span_v())
    }

    /// Convert a screen position to `(ix, iy)` bin indices, wrapping on periodic axes
    /// when `wrap_outside` is true (used during periodic region drags).
    pub fn screen_to_bin(
        self,
        r: Rect,
        p: Pos2,
        s: &hive_analytics::landscape::Surface,
        wrap_outside: bool,
    ) -> (usize, usize) {
        let (u, v) = self.screen_to_uv(r, p);
        let map_axis = |t: f32, n: usize, periodic: bool| -> usize {
            let raw = (t * n as f32).floor() as isize;
            if periodic && wrap_outside {
                raw.rem_euclid(n as isize) as usize
            } else {
                raw.clamp(0, n as isize - 1) as usize
            }
        };
        (
            map_axis(u, s.x.bins, s.x.periodic),
            map_axis(v, s.y.bins, s.y.periodic),
        )
    }

    /// Zoom around a screen-normalized point `(su, sv)` in `[0, 1]^2`.
    /// `factor > 1.0` zooms in; `factor < 1.0` zooms out.
    pub fn zoom_at(&mut self, su: f32, sv: f32, factor: f32, max_zoom: f32) {
        let min_span = (1.0 / max_zoom.max(1.0)).clamp(1.0 / 128.0, 1.0);
        let su = su.clamp(0.0, 1.0);
        let sv = sv.clamp(0.0, 1.0);
        let anchor_u = self.u0 + su * self.span_u();
        let anchor_v = self.v0 + sv * self.span_v();
        let new_span_u = (self.span_u() / factor).clamp(min_span, 1.0);
        let new_span_v = (self.span_v() / factor).clamp(min_span, 1.0);
        let mut u0 = anchor_u - su * new_span_u;
        let mut v0 = anchor_v - sv * new_span_v;
        u0 = u0.clamp(0.0, 1.0 - new_span_u);
        v0 = v0.clamp(0.0, 1.0 - new_span_v);
        self.u0 = u0;
        self.u1 = u0 + new_span_u;
        self.v0 = v0;
        self.v1 = v0 + new_span_v;
    }

    /// Pan by normalized viewport fractions `(dsu, dsv)` where positive `dsu` moves
    /// the camera right (dragging canvas left).
    pub fn pan(&mut self, dsu: f32, dsv: f32) {
        let span_u = self.span_u();
        let span_v = self.span_v();
        let u0 = (self.u0 + dsu * span_u).clamp(0.0, 1.0 - span_u);
        let v0 = (self.v0 + dsv * span_v).clamp(0.0, 1.0 - span_v);
        self.u0 = u0;
        self.u1 = u0 + span_u;
        self.v0 = v0;
        self.v1 = v0 + span_v;
    }
}

/// Compute inclusive `(start, end)` bin range from a drag `origin` to `current`.
/// On a periodic axis, picks the shorter arc so dragging across a periodic seam
/// produces a reversed `(start > end)` wrapping interval.
pub(crate) fn drag_interval(
    origin: usize,
    current: usize,
    bins: usize,
    periodic: bool,
) -> (usize, usize) {
    if !periodic || bins == 0 {
        return (origin.min(current), origin.max(current));
    }
    let origin = origin % bins;
    let current = current % bins;
    let fwd = (current + bins - origin) % bins;
    let bwd = (origin + bins - current) % bins;
    if fwd <= bwd {
        (origin, current)
    } else {
        (current, origin)
    }
}
