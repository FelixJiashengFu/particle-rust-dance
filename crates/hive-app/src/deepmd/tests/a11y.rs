use super::super::dynamics::MAX_STEPS;
use super::super::view::Panel;
use crate::ui::{
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::amber,
    themes::{color32, pal, set_pal, AppearanceState, THEMES},
};
use egui::{accesskit, Color32, Event, Key, Modifiers, Pos2, RawInput, Rect, Role};

struct Harness {
    ctx: egui::Context,
    panel: Panel,
    lang: UiLang,
    focus: ModalFocusState,
}

impl Harness {
    fn new() -> Self {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut panel = Panel::new();
        panel.playing = false;
        Self {
            ctx,
            panel,
            lang: UiLang::En,
            focus: ModalFocusState::default(),
        }
    }

    fn run(&mut self, events: Vec<Event>) -> (bool, egui::FullOutput) {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1040., 720.))),
            events,
            ..Default::default()
        };
        let mut closed = false;
        let mut out = self.ctx.run_ui(raw, |ui| {
            closed = self.panel.show(ui, &mut self.lang, &mut self.focus);
        });
        out.textures_delta.clear();
        (closed, out)
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) -> (bool, egui::FullOutput) {
        self.run(vec![Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }])
    }

    fn click(&mut self, pos: Pos2) -> (bool, egui::FullOutput) {
        self.run(vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
            Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ])
    }
}

fn center(b: accesskit::Rect) -> Pos2 {
    Pos2::new(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32)
}

fn find_bounds(out: &egui::FullOutput, role: Role, needle: &str) -> accesskit::Rect {
    out.platform_output
        .accesskit_update
        .as_ref()
        .expect("accesskit update")
        .nodes
        .iter()
        .find(|(_, n)| n.role() == role && n.label().is_some_and(|label| label.contains(needle)))
        .and_then(|(_, n)| n.bounds())
        .unwrap_or_else(|| panic!("missing {role:?} node containing {needle:?}"))
}

fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let lin = |c: u8| {
        let s = f64::from(c) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum = |c: Color32| 0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b());
    let (la, lb) = (lum(a), lum(b));
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[test]
fn canvas_accesskit_labels_expose_3d_viewport_and_2d_plot() {
    let mut h = Harness::new();
    let (_, out) = h.run(vec![]);
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    assert!(update.nodes.iter().any(|(_, n)| {
        n.role() == Role::Canvas
            && n.label()
                .is_some_and(|l| l.contains(h.lang.tr(Msg::DeepmdLab)))
    }));
    assert!(update.nodes.iter().any(|(_, n)| {
        n.role() == Role::Canvas
            && n.label()
                .is_some_and(|l| l.contains(h.lang.tr(Msg::DeepmdCc)) && l.contains('Å'))
    }));
}

#[test]
fn scene_focus_ring_keyboard_orbit_zoom_reset_and_escape() {
    let mut h = Harness::new();
    let (_, out_unfocused) = h.run(vec![]);
    let unfocused_shapes = out_unfocused.shapes.len();
    let canvas = find_bounds(&out_unfocused, Role::Canvas, h.lang.tr(Msg::DeepmdLab));

    h.click(center(canvas));
    let (_, out_focused) = h.run(vec![]);
    assert!(
        out_focused.shapes.len() > unfocused_shapes,
        "focusing the 3D viewport must paint a focus ring"
    );

    let (yaw0, elev0, zoom0) = (h.panel.view.yaw, h.panel.view.elevation, h.panel.view.zoom);
    h.key(Key::ArrowRight, Modifiers::NONE);
    let dy_normal = h.panel.view.yaw - yaw0;
    assert!(dy_normal > 0.1);

    h.key(Key::ArrowRight, Modifiers::SHIFT);
    let dy_fine = h.panel.view.yaw - (yaw0 + dy_normal);
    assert!(dy_fine > 0.01 && dy_fine < dy_normal * 0.5);

    h.key(Key::ArrowLeft, Modifiers::NONE);
    assert!(h.panel.view.yaw < yaw0 + dy_normal + dy_fine);

    h.key(Key::ArrowDown, Modifiers::NONE);
    assert!(h.panel.view.elevation > elev0 + 0.1);
    h.key(Key::ArrowUp, Modifiers::SHIFT);
    assert!(h.panel.view.elevation > elev0 + 0.05);

    h.key(Key::Equals, Modifiers::NONE);
    assert!(h.panel.view.zoom > zoom0 + 0.05);
    let zoomed = h.panel.view.zoom;
    h.key(Key::Minus, Modifiers::NONE);
    assert!(h.panel.view.zoom < zoomed);

    h.key(Key::R, Modifiers::NONE);
    assert!((h.panel.view.yaw - yaw0).abs() < 1e-5);
    assert!((h.panel.view.elevation - elev0).abs() < 1e-5);
    assert!((h.panel.view.zoom - zoom0).abs() < 1e-5);

    h.key(Key::ArrowLeft, Modifiers::NONE);
    assert!((h.panel.view.yaw - yaw0).abs() > 0.1);
    h.key(Key::Home, Modifiers::NONE);
    assert!((h.panel.view.yaw - yaw0).abs() < 1e-5);

    let (closed, _) = h.key(Key::Escape, Modifiers::NONE);
    assert!(closed, "Escape must still close DeePMD lab when focused");
}

#[test]
fn single_pointer_orbit_and_zoom_buttons_update_camera() {
    let mut h = Harness::new();
    let (_, out) = h.run(vec![]);
    let (yaw0, elev0, zoom0) = (h.panel.view.yaw, h.panel.view.elevation, h.panel.view.zoom);

    let left = find_bounds(&out, Role::Button, h.lang.tr(Msg::OrbitLeftLeft));
    h.click(center(left));
    assert!(h.panel.view.yaw < yaw0 - 0.1);

    let right = find_bounds(&out, Role::Button, h.lang.tr(Msg::OrbitRightRight));
    h.click(center(right));
    assert!((h.panel.view.yaw - yaw0).abs() < 1e-5);

    let up = find_bounds(&out, Role::Button, h.lang.tr(Msg::OrbitUpUp));
    h.click(center(up));
    assert!(h.panel.view.elevation < elev0 - 0.1);

    let down = find_bounds(&out, Role::Button, h.lang.tr(Msg::OrbitDownDown));
    h.click(center(down));
    assert!((h.panel.view.elevation - elev0).abs() < 1e-5);

    let zoom_in = find_bounds(&out, Role::Button, h.lang.tr(Msg::ZoomInPlus));
    h.click(center(zoom_in));
    assert!(h.panel.view.zoom > zoom0 + 0.05);

    let zoom_out = find_bounds(&out, Role::Button, h.lang.tr(Msg::ZoomOut));
    h.click(center(zoom_out));
    assert!((h.panel.view.zoom - zoom0).abs() < 1e-4);
}

#[test]
fn dynamic_banners_emit_alert_and_status_live_regions() {
    let mut h = Harness::new();
    h.panel.guard = true;
    let first = h.panel.frames[0].clone();
    h.panel.frames.resize(MAX_STEPS + 1, first);
    h.panel.cursor = MAX_STEPS;
    h.panel.notice = "/tmp/cyclohexane-deepmd".into();
    h.panel.notice_is_error = false;

    let (_, out) = h.run(vec![]);
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let has_live = |role: Role, live: accesskit::Live, needle: &str| {
        update.nodes.iter().any(|(_, n)| {
            n.role() == role
                && n.live() == Some(live)
                && n.is_live_atomic()
                && n.label().is_some_and(|l| l.contains(needle))
        })
    };
    assert!(has_live(
        Role::Alert,
        accesskit::Live::Assertive,
        h.lang.tr(Msg::DeepmdWarning)
    ));
    assert!(has_live(
        Role::Status,
        accesskit::Live::Polite,
        h.lang.tr(Msg::DeepmdLimit)
    ));
    assert!(has_live(
        Role::Status,
        accesskit::Live::Polite,
        "/tmp/cyclohexane-deepmd"
    ));

    h.panel.notice = "export failed: permission denied".into();
    h.panel.notice_is_error = true;
    let (_, out_err) = h.run(vec![]);
    let err_update = out_err
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    assert!(err_update.nodes.iter().any(|(_, n)| {
        n.role() == Role::Alert
            && n.live() == Some(accesskit::Live::Assertive)
            && n.is_live_atomic()
            && n.label().is_some_and(|l| l.contains("permission denied"))
    }));
}

#[test]
fn amber_meets_wcag_contrast_across_all_30_themes() {
    let prev = pal();
    assert_eq!(THEMES.len(), 30);
    for preset in THEMES {
        let palette = AppearanceState {
            theme_id: preset.id.into(),
            ..Default::default()
        }
        .palette();
        set_pal(palette);
        let ratio = contrast_ratio(amber(), color32(pal().panel_tint));
        assert!(
            ratio >= 4.5,
            "theme {} amber contrast {ratio:.2} < 4.5",
            preset.id
        );
    }
    set_pal(prev);
}
