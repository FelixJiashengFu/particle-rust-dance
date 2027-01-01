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

#[test]
fn bin_rescaling_preserves_regular_and_periodic_seam_bounds() {
    assert_eq!(controls::rescale_region_axis(33, 2, 36, 72), (66, 5));
    assert_eq!(controls::rescale_region_axis(7, 11, 36, 72), (14, 23));
    assert_eq!(controls::rescale_region_axis(14, 23, 72, 36), (7, 11));
    assert_eq!(controls::rescale_region_axis(0, 35, 36, 18), (0, 17));
    // Extreme coarsening of a wrapping interval collapses cleanly to the full axis.
    assert_eq!(controls::rescale_region_axis(30, 5, 36, 2), (0, 1));
}

#[test]
fn periodic_drag_wraps_across_seams_and_non_periodic_clamps() {
    assert_eq!(map::viewport::drag_interval(34, 1, 36, true), (34, 1));
    assert_eq!(map::viewport::drag_interval(1, 34, 36, true), (34, 1));
    assert_eq!(map::viewport::drag_interval(5, 12, 36, true), (5, 12));
    assert_eq!(map::viewport::drag_interval(12, 5, 36, true), (5, 12));
    assert_eq!(map::viewport::drag_interval(34, 1, 36, false), (1, 34));
}

#[test]
fn viewport_zoom_pan_and_reset_keep_bounds_normalized() {
    let mut vp = map::viewport::Viewport::default();
    assert!(!vp.is_zoomed());
    vp.zoom_at(0.5, 0.5, 2.0, 16.0);
    assert!(vp.is_zoomed());
    assert!((vp.u0 - 0.25).abs() < 1e-5 && (vp.u1 - 0.75).abs() < 1e-5);
    assert!((vp.v0 - 0.25).abs() < 1e-5 && (vp.v1 - 0.75).abs() < 1e-5);
    vp.pan(2.0, -2.0);
    assert!((vp.u1 - 1.0).abs() < 1e-5 && vp.v0.abs() < 1e-5);
    vp.reset();
    assert!(!vp.is_zoomed());
}

#[test]
fn live_grid_preview_matches_applied_delta_f_and_detects_overlap() {
    use hive_analytics::landscape::{analyze, Axis, Observation, Region};
    let x = Axis {
        min: 0.0,
        max: 4.0,
        bins: 4,
        periodic: true,
    };
    let y = Axis {
        min: 0.0,
        max: 4.0,
        bins: 4,
        periodic: false,
    };
    let obs = [
        Observation {
            x: 0.5,
            y: 0.5,
            weight: 3.0,
        },
        Observation {
            x: 3.5,
            y: 0.5,
            weight: 1.0,
        },
        Observation {
            x: 2.5,
            y: 2.5,
            weight: 2.0,
        },
    ];
    let surface = analyze(&obs, x, y).unwrap();
    // Periodic seam-wrapping region A covers x = 3 and x = 0 at y = 0 (total weight 4)
    let a = Region {
        x_start: 3,
        x_end: 0,
        y_start: 0,
        y_end: 0,
    };
    // Region B covers x = 2, y = 2 (total weight 2)
    let b = Region {
        x_start: 2,
        x_end: 2,
        y_start: 2,
        y_end: 2,
    };
    let prev = preview::grid_preview(&surface, a, b);
    assert!(prev.valid && !prev.overlap);
    assert_eq!((prev.count_a, prev.count_b), (2, 1));
    assert!((prev.delta_f_kbt.unwrap() - 2.0_f64.ln()).abs() < 1e-12);

    // Overlapping region yields overlap = true and delta_f_kbt = None.
    let overlap_prev = preview::grid_preview(&surface, a, a);
    assert!(overlap_prev.overlap && overlap_prev.delta_f_kbt.is_none());

    // Marching squares contours emit segments on a populated surface.
    let segs = map::contours::compute_contours(&surface, 2.0, 4);
    assert!(segs.is_empty()); // sparse 4x4 grid has no full 2x2 occupied dual cell
    let dense: Vec<Observation> = (0..4)
        .flat_map(|j| {
            (0..4).map(move |i| Observation {
                x: i as f64 + 0.5,
                y: j as f64 + 0.5,
                weight: (1 + i + j) as f64,
            })
        })
        .collect();
    let dense_surface = analyze(&dense, x, y).unwrap();
    let dense_segs = map::contours::compute_contours(&dense_surface, 2.0, 4);
    assert!(!dense_segs.is_empty());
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
