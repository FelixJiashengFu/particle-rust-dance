use hive_analytics::ConfigMismatchPolicy;
use tempfile::TempDir;

use super::fixtures::build_sweep_bundle;
use crate::studio::bundle::{prepare_bundle_run, BundleLoadResult};
use crate::ui::analytics_tab::bundle_panel::show_bundle_summary;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;

#[test]
fn bundle_panel_renders_in_all_locales_without_overflow() {
    for include_xyz in [true, false] {
        let tmp = TempDir::new().unwrap();
        build_sweep_bundle(tmp.path(), include_xyz, true, true);
        let bundle_ctx = match prepare_bundle_run(
            tmp.path(),
            None,
            64 * 1024 * 1024,
            2048,
            None,
            ConfigMismatchPolicy::FallbackToSynthesized,
        )
        .expect("load sweep bundle")
        {
            BundleLoadResult::Trajectory(p) => p.bundle.expect("bundle context"),
            BundleLoadResult::AnalyticsOnly(p) => p.bundle,
            _ => panic!("unexpected bundle load result"),
        };
        let egui_ctx = egui::Context::default();
        let panel_width = 300.0;
        for lang in [UiLang::En, UiLang::Zh, UiLang::Uk, UiLang::Fr, UiLang::De] {
            let mut action = AnalyticsAction::None;
            let mut out = egui_ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(panel_width, 600.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_bundle_summary(ui, lang, &bundle_ctx, &mut action);
                    assert!(
                        ui.min_rect().width() <= panel_width + 4.0,
                        "bundle panel overflowed {panel_width}px in {lang:?} (xyz={include_xyz}): {}",
                        ui.min_rect().width()
                    );
                },
            );
            out.textures_delta.clear();
            assert!(matches!(action, AnalyticsAction::None));
        }
    }
}

#[test]
fn sweep_summary_row_click_emits_select_bundle_run() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle") else {
        panic!("expected AnalyticsOnly");
    };
    let bundle_ctx = prepared.bundle;
    let egui_ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(360.0, 600.0));

    let mut target_pos = None;
    let mut out1 = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            let mut action = AnalyticsAction::None;
            show_bundle_summary(ui, UiLang::En, &bundle_ctx, &mut action);
        },
    );
    for shape in &out1.shapes {
        if let egui::epaint::Shape::Text(t) = &shape.shape {
            if t.galley.text().contains("#1 ") {
                target_pos = Some(t.pos + egui::vec2(8.0, 6.0));
                break;
            }
        }
    }
    out1.textures_delta.clear();
    let click_pos = target_pos.expect("found condition #1 row label in sweep summary table");

    let mut emitted = AnalyticsAction::None;
    let mut out2 = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ui| {
            show_bundle_summary(ui, UiLang::En, &bundle_ctx, &mut emitted);
        },
    );
    out2.textures_delta.clear();
    assert!(
        matches!(
            emitted,
            AnalyticsAction::SelectBundleRun {
                condition_index: 1,
                run_index: 0
            }
        ),
        "expected SelectBundleRun for condition 1, got {emitted:?}"
    );
}

fn click_events(pos: egui::Pos2) -> Vec<egui::Event> {
    vec![
        egui::Event::PointerMoved(pos),
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ]
}

fn run_bundle_frame(
    ctx: &egui::Context,
    screen: egui::Rect,
    bundle: &crate::studio::bundle::BundleRunContext,
    events: Vec<egui::Event>,
) -> (Vec<(String, egui::Pos2)>, AnalyticsAction) {
    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        },
        |ui| {
            show_bundle_summary(ui, UiLang::En, bundle, &mut action);
        },
    );
    let texts = out
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::epaint::Shape::Text(t) => Some((t.galley.text().to_string(), t.pos)),
            _ => None,
        })
        .collect();
    out.textures_delta.clear();
    (texts, action)
}

#[test]
fn sweep_table_header_click_toggles_sort_and_warnings_filter_hides_clean_rows() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle") else {
        panic!("expected AnalyticsOnly");
    };
    let mut bundle = prepared.bundle;
    if let Some(m) = bundle.sweep_rows[0].metrics.get_mut("potential_energy") {
        m.warning_count = 0;
    }
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(380.0, 720.0));

    let (texts, _) = run_bundle_frame(&ctx, screen, &bundle, Vec::new());
    let is_row = |t: &str, idx: usize| t.starts_with(&format!("#{idx} ")) && !t.contains('(');
    let y0 = texts
        .iter()
        .find(|(t, _)| is_row(t, 0))
        .expect("row #0")
        .1
        .y;
    let y1 = texts
        .iter()
        .find(|(t, _)| is_row(t, 1))
        .expect("row #1")
        .1
        .y;
    assert!(y0 < y1, "default sort must be ascending: y0={y0}, y1={y1}");

    // Click Condition header to toggle descending sort
    let cond_hdr = texts
        .iter()
        .find(|(t, _)| t.starts_with("Condition "))
        .expect("Condition sort header")
        .1
        + egui::vec2(10.0, 6.0);
    let _ = run_bundle_frame(&ctx, screen, &bundle, click_events(cond_hdr));
    let (texts_desc, _) = run_bundle_frame(&ctx, screen, &bundle, Vec::new());
    let y0_desc = texts_desc
        .iter()
        .find(|(t, _)| is_row(t, 0))
        .expect("row #0 desc")
        .1
        .y;
    let y1_desc = texts_desc
        .iter()
        .find(|(t, _)| is_row(t, 1))
        .expect("row #1 desc")
        .1
        .y;
    assert!(
        y1_desc < y0_desc,
        "clicking Condition header must sort descending: y1={y1_desc}, y0={y0_desc}"
    );

    // Click Warnings only toggle to filter out clean condition #0
    let warn_pos = texts_desc
        .iter()
        .find(|(t, _)| t == "Warnings only")
        .expect("Warnings only toggle")
        .1
        + egui::vec2(8.0, 6.0);
    let _ = run_bundle_frame(&ctx, screen, &bundle, click_events(warn_pos));
    let (texts_warn, _) = run_bundle_frame(&ctx, screen, &bundle, Vec::new());
    assert!(
        !texts_warn.iter().any(|(t, _)| is_row(t, 0)),
        "clean condition #0 should be filtered out: {texts_warn:?}"
    );
    assert!(
        texts_warn.iter().any(|(t, _)| is_row(t, 1)),
        "warned condition #1 should remain visible: {texts_warn:?}"
    );
}

#[test]
fn sweep_save_csv_button_emits_save_sweep_summary_csv() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle") else {
        panic!("expected AnalyticsOnly");
    };
    let bundle = prepared.bundle;
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(380.0, 720.0));

    let (texts, _) = run_bundle_frame(&ctx, screen, &bundle, Vec::new());
    let csv_pos = texts
        .iter()
        .find(|(t, _)| t == "Save CSV")
        .expect("Save CSV button")
        .1
        + egui::vec2(10.0, 6.0);
    let (_, action) = run_bundle_frame(&ctx, screen, &bundle, click_events(csv_pos));
    assert_eq!(action, AnalyticsAction::SaveSweepSummaryCsv);
}

#[test]
fn response_plot_click_emits_select_bundle_run_and_multi_axis_fits_width() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle") else {
        panic!("expected AnalyticsOnly");
    };
    let mut bundle = prepared.bundle;
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(380.0, 720.0));

    // Settle plot bounds across a couple of frames, then locate the plot right-top point (cond #1: x=1.5, y=-35.0)
    let _ = run_bundle_frame(&ctx, screen, &bundle, Vec::new());
    let mut emitted = AnalyticsAction::None;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            show_bundle_summary(ui, UiLang::En, &bundle, &mut emitted);
        },
    );
    // Find the warning diamond/point shape or scan plot bounds for condition #1
    let mut plot_rect = None;
    for shape in &out.shapes {
        if let egui::epaint::Shape::Text(t) = &shape.shape {
            if t.galley.text() == "targetVelocity" {
                // X-axis label sits immediately below the plot frame
                plot_rect = Some(egui::Rect::from_min_max(
                    egui::pos2(40.0, t.pos.y - 115.0),
                    egui::pos2(360.0, t.pos.y - 12.0),
                ));
                break;
            }
        }
    }
    out.textures_delta.clear();
    let rect = plot_rect.expect("response plot rendered with X-axis label");

    // Condition #0 is at (1.0, -39.95) [bottom-left] and Condition #1 is at (1.5, -35.0) [top-right]
    let mut got_cond1 = false;
    for fx in [0.85f32, 0.90, 0.94, 0.80] {
        for fy in [0.10f32, 0.15, 0.20, 0.25] {
            let p = egui::pos2(
                rect.left() + rect.width() * fx,
                rect.top() + rect.height() * fy,
            );
            let (_, act) = run_bundle_frame(&ctx, screen, &bundle, click_events(p));
            if matches!(
                act,
                AnalyticsAction::SelectBundleRun {
                    condition_index: 1,
                    run_index: 0
                }
            ) {
                got_cond1 = true;
                break;
            }
        }
        if got_cond1 {
            break;
        }
    }
    assert!(
        got_cond1,
        "clicking condition #1 point on response plot must emit SelectBundleRun"
    );

    // Multi-axis sweep renders X-axis selector without overflowing 300px panel width
    bundle
        .parameter_axes
        .push(crate::study_bundle::ParameterAxisRef {
            path: "simulation.repulsion".to_string(),
            values: vec![1.0, 2.0],
        });
    for (idx, row) in bundle.sweep_rows.iter_mut().enumerate() {
        row.params
            .insert("simulation.repulsion".to_string(), (idx + 1) as f64);
    }
    let narrow = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 720.0));
    let mut out_multi = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(narrow),
            ..Default::default()
        },
        |ui| {
            let mut act = AnalyticsAction::None;
            show_bundle_summary(ui, UiLang::En, &bundle, &mut act);
            assert!(
                ui.min_rect().width() <= 304.0,
                "multi-axis bundle panel overflowed 300px: {}",
                ui.min_rect().width()
            );
        },
    );
    let has_x_axis = out_multi.shapes.iter().any(|s| match &s.shape {
        egui::epaint::Shape::Text(t) => t.galley.text().contains("X-axis"),
        _ => false,
    });
    out_multi.textures_delta.clear();
    assert!(has_x_axis, "multi-axis sweep must show X-axis selector");
}
