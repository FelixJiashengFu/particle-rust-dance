use super::*;
use serde_json::json;

fn profile() -> Value {
    json!({
        "unit":"nm","min":0.0,"max":3.0,"iterations":14,"residual":1e-10,
        "warnings":["internal_sampling_gap","weak_peak_support"],
        "bins":[
            {"center":0.5,"count":2,"contributing_windows":1,"free_energy_kbt":0.0,"probability":0.6},
            {"center":1.5,"count":0,"contributing_windows":0,"free_energy_kbt":null,"probability":0.0},
            {"center":2.5,"count":40,"contributing_windows":2,"free_energy_kbt":0.405465,"probability":0.4}
        ],
        "bootstrap":{"reference_bin":2,"requested":100,"solved_with_reference":94,"block_size":3,
            "intervals":[{"lower_kbt":-0.15,"upper_kbt":0.2},{},{}]},
        "windows":[{"label":"w00","center":1.0,"count":20,"kappa":3.0,"offset_kbt":0.4},
            {"label":"w01","center":2.0,"count":22,"kappa":3.0,"offset_kbt":0.7}],
        "adjacent_overlap":[{"coefficient":0.32}],"sampling":[{"stride":10},{"stride":10}]
    })
}

#[test]
fn gaps_stay_empty_and_reference_uses_the_wham_gauge() {
    let input = profile();
    let reference = json!({"subtracted_offset_kbt":0.25,"bins":[
        {"center_nm":1.5,"reference_kbt":0.8},{"center_nm":2.5,"reference_kbt":0.1}]});
    let bins = collect_bins(&input, &input, &reference);
    assert_eq!(bins[1].probability, None);
    assert_eq!(bins[1].analytic, None);
    assert_eq!(bins[2].analytic, Some(0.35));
    let mut results = Results::new();
    results.initialize(&bins, &input);
    assert_eq!(results.anchor, Some(2));
    assert_eq!(results.cursor, 0);
    assert_eq!(results.limits(&bins), (-0.15, 0.405465));
    results.probability = true;
    assert_eq!(results.limits(&bins), (0., 0.6));
}

#[test]
fn renders_both_scales_with_and_without_overlays_in_every_language() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let input = profile();
    let mb = json!({"bins":input["bins"],"comparison":{"passed":false,"rmse_kbt":0.4,"total_variation":0.1}});
    let reference = json!({"passed":true,"subtracted_offset_kbt":0.25,"bins":[{"center_nm":2.5,"reference_kbt":0.1}]});
    let mut panel = Results::new();
    for l in UiLang::ALL {
        for (width, probability) in [(350., false), (960., true), (1400., false)] {
            panel.probability = probability;
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 920.),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    panel.show(
                        ui,
                        l,
                        &input,
                        (width > 350.).then_some(&mb),
                        (width > 350.).then_some(&reference),
                    );
                });
            });
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(output.platform_output.accesskit_update.is_some());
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

#[test]
fn wham_chart_exposes_canvas_role_focus_ring_and_live_status() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let input = profile();
    let mut panel = Results::new();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960., 920.));

    let run = |panel: &mut Results, events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    panel.show(ui, UiLang::En, &input, None, None);
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    let first = run(&mut panel, vec![]);
    let update = first.platform_output.accesskit_update.unwrap();
    let canvas_id = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::Canvas && n.label() == Some("WHAM free-energy profile")
        })
        .map(|(id, _)| *id)
        .expect("missing Role::Canvas AccessKit node for WHAM chart");

    let mut focused = None;
    for _ in 0..40 {
        let out = run(
            &mut panel,
            vec![egui::Event::Key {
                key: egui::Key::Tab,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        if out
            .platform_output
            .accesskit_update
            .as_ref()
            .is_some_and(|u| u.focus == canvas_id)
        {
            focused = Some(out);
            break;
        }
    }
    let focused = focused.expect("Tab should reach the WHAM chart canvas");
    assert!(
        has_focus_ring_rect(&focused.shapes),
        "expected focus ring when WHAM chart has focus"
    );

    let before = panel.cursor;
    let moved = run(
        &mut panel,
        vec![egui::Event::Key {
            key: egui::Key::ArrowRight,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(panel.cursor, before + 1);
    let moved_update = moved.platform_output.accesskit_update.unwrap();
    assert!(
        moved_update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Status
                && n.live() == Some(egui::accesskit::Live::Polite)
                && n.label()
                    .is_some_and(|s| s.contains("CV ") && s.contains("kBT"))
        }),
        "expected polite Role::Status live readout for WHAM chart"
    );
}
