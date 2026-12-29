use super::*;
use std::time::{Duration, Instant};

fn idle(page: &mut Page, ctx: &egui::Context) {
    let start = Instant::now();
    while page.jobs.is_some() {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(8));
        page.poll(ctx, true);
    }
    assert!(page.error.is_none(), "{:?}", page.error);
}

#[test]
fn surface_transitions_preserve_original_rows_export_and_reject_wrong_reference() {
    let ctx = egui::Context::default();
    let mut p = Page::default();
    p.poll(&ctx, true);
    idle(&mut p, &ctx);
    let tmp = tempfile::tempdir().unwrap();
    let path = p.profile().unwrap();
    let sha = crate::study_bundle::sha256_file(path).unwrap();
    let check = tmp.path().join("comparison.json");
    let json = serde_json::json!({"schema":"particle-landscape-benchmark/1","profile_sha256":sha,"passed":true});
    fs::write(&check, json.to_string()).unwrap();
    p.attach(&check);
    assert!(p.check.is_some());
    p.save(&ctx, tmp.path().to_owned());
    idle(&mut p, &ctx);
    assert!(p
        .saved
        .as_ref()
        .unwrap()
        .with_file_name("benchmark.json")
        .exists());
    let settings = p.draft.as_mut().unwrap();
    settings.first = 18;
    assert!(p.profile().is_none());
    p.analyze(&ctx);
    idle(&mut p, &ctx);
    assert!(p.check.is_none());
    assert_eq!(p.active.as_ref().unwrap().study.selection.first_frame, 18);
    p.attach(&check);
    assert!(p.error.is_some() && p.check.is_none());
}

#[test]
fn five_language_heatmaps_render_at_narrow_and_desktop_sizes() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut page = Page::default();
    page.poll(&ctx, true);
    idle(&mut page, &ctx);
    for l in UiLang::ALL {
        for width in [480., 1190., 1536.] {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 850.),
                )),
                ..Default::default()
            };
            let mut o = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    assert!(page.show(ui, l).is_none());
                });
            });
            o.textures_delta.clear();
            assert!(!o.shapes.is_empty());
            assert!(o.platform_output.accesskit_update.is_some());
        }
    }
}

fn has_focus_ring_rect(shapes: &[egui::epaint::ClippedShape]) -> bool {
    let (core, halo) = crate::ui::glass::focus_ring_colors();
    let (mut saw_core, mut saw_halo) = (false, false);
    fn scan(
        shape: &egui::epaint::Shape,
        core: egui::Color32,
        halo: egui::Color32,
        sc: &mut bool,
        sh: &mut bool,
    ) {
        match shape {
            egui::epaint::Shape::Rect(r) => {
                if r.stroke.color == core {
                    *sc = true;
                }
                if r.stroke.color == halo {
                    *sh = true;
                }
            }
            egui::epaint::Shape::Vec(v) => {
                for s in v {
                    scan(s, core, halo, sc, sh);
                }
            }
            _ => {}
        }
    }
    for cs in shapes {
        scan(&cs.shape, core, halo, &mut saw_core, &mut saw_halo);
    }
    saw_core && saw_halo
}

fn key_event(key: egui::Key) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }
}

#[test]
fn landscape_heatmap_exposes_canvas_focus_ring_and_live_cursor_readout() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut page = Page::default();
    page.poll(&ctx, true);
    idle(&mut page, &ctx);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280., 850.));

    let run = |page: &mut Page, events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    page.show(ui, UiLang::En);
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    let first = run(&mut page, vec![]);
    let update = first.platform_output.accesskit_update.unwrap();
    let canvas_id = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::Canvas
                && n.label()
                    .is_some_and(|l| l.contains("2D free-energy landscape"))
        })
        .map(|(id, _)| *id)
        .expect("missing Role::Canvas AccessKit node for 2D landscape heatmap");

    // Tab until the heatmap canvas receives keyboard focus and verify focus ring + arrow navigation.
    let mut focused_out = None;
    for _ in 0..80 {
        let out = run(&mut page, vec![key_event(egui::Key::Tab)]);
        if out
            .platform_output
            .accesskit_update
            .as_ref()
            .is_some_and(|u| u.focus == canvas_id)
        {
            focused_out = Some(out);
            break;
        }
    }
    let focused_out = focused_out.expect("Tab should reach the 2D landscape heatmap canvas");
    assert!(
        has_focus_ring_rect(&focused_out.shapes),
        "expected focus ring when landscape heatmap canvas has focus"
    );

    let moved_out = run(&mut page, vec![key_event(egui::Key::ArrowRight)]);
    let moved_update = moved_out.platform_output.accesskit_update.unwrap();
    assert!(
        moved_update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Status
                && n.live() == Some(egui::accesskit::Live::Polite)
                && n.label()
                    .is_some_and(|s| s.contains("X ") && s.contains("ESS "))
        }),
        "expected polite Role::Status live readout after arrow navigation on heatmap"
    );
}

#[test]
fn landscape_view_exposes_live_regions_for_processing_stale_and_error_states() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut page = Page::default();
    page.poll(&ctx, true);
    idle(&mut page, &ctx);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280., 850.));

    page.draft.as_mut().unwrap().first = 5;
    page.error = Some("Landscape test error".into());
    let (_tx, rx) = mpsc::channel();
    page.jobs = Some(Worker {
        rx,
        cancel: Arc::new(AtomicBool::new(false)),
        cancellable: true,
    });

    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                page.show(ui, UiLang::En);
            });
        },
    );
    out.textures_delta.clear();
    let update = out.platform_output.accesskit_update.unwrap();
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Alert
                && n.live() == Some(egui::accesskit::Live::Assertive)
                && n.label() == Some("Landscape test error")
        }),
        "expected assertive Role::Alert live region for landscape error banner"
    );
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Status
                && n.live() == Some(egui::accesskit::Live::Polite)
                && n.label().is_some_and(|s| {
                    s.contains("Processing data") && s.contains("Showing the last result")
                })
        }),
        "expected polite Role::Status live region for landscape processing and stale banners"
    );
}
