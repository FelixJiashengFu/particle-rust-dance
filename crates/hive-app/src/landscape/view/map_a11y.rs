use egui::{EventFilter, Key, Modifiers, Ui};
use hive_analytics::landscape::Surface;

pub(super) fn default_cursor(s: &Surface) -> (usize, usize) {
    let k = s
        .cells
        .iter()
        .position(|c| c.free_energy_kbt == Some(0.))
        .unwrap_or(0);
    (k % s.x.bins, k / s.x.bins)
}

pub(super) fn handle_keyboard(
    ui: &mut Ui,
    resp: &egui::Response,
    s: &Surface,
    cursor: &mut Option<(usize, usize)>,
) {
    if !resp.has_focus() {
        return;
    }
    if resp.gained_focus() {
        ui.ctx().request_repaint();
        cursor.get_or_insert_with(|| default_cursor(s));
    }
    ui.memory_mut(|m| {
        m.set_focus_lock_filter(
            resp.id,
            EventFilter {
                tab: false,
                horizontal_arrows: true,
                vertical_arrows: true,
                escape: true,
            },
        );
    });
    let (mut x, mut y) = cursor.unwrap_or_else(|| default_cursor(s));
    let step = |i: usize, d: isize, bins: usize, periodic: bool| -> usize {
        if periodic {
            (i as isize + d).rem_euclid(bins as isize) as usize
        } else {
            (i as isize + d).clamp(0, bins.saturating_sub(1) as isize) as usize
        }
    };
    let mut moved = false;
    ui.input_mut(|input| {
        for (key, dx, dy) in [
            (Key::ArrowLeft, -1, 0),
            (Key::ArrowRight, 1, 0),
            (Key::ArrowUp, 0, 1),
            (Key::ArrowDown, 0, -1),
        ] {
            if input.consume_key(Modifiers::NONE, key) {
                x = step(x, dx, s.x.bins, s.x.periodic);
                y = step(y, dy, s.y.bins, s.y.periodic);
                moved = true;
            }
        }
    });
    if moved {
        *cursor = Some((x, y));
    }
}

pub(super) fn cursor_readout(
    cursor: Option<(usize, usize)>,
    s: &Surface,
    fmt: fn(f64) -> String,
) -> String {
    let Some((x, y)) = cursor else {
        return String::new();
    };
    let c = &s.cells[y * s.x.bins + x];
    format!(
        "X {} Y {} F {} kBT P {} N {} ESS {}",
        fmt(s.x.center(x)),
        fmt(s.y.center(y)),
        c.free_energy_kbt.map_or("—".into(), fmt),
        fmt(c.probability),
        c.count,
        fmt(c.kish_ess)
    )
}
