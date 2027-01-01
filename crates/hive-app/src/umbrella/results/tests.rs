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
    let hists = vec![
        WindowHistogram {
            label: "w00".into(),
            center: 1.0,
            counts: vec![2, 0, 18],
            mean: 1.1,
            std_dev: 0.25,
            min: 0.5,
            max: 2.5,
        },
        WindowHistogram {
            label: "w01".into(),
            center: 2.0,
            counts: vec![0, 0, 22],
            mean: 2.1,
            std_dev: 0.2,
            min: 2.0,
            max: 2.5,
        },
    ];
    let baseline = Baseline::from_profile("Baseline".into(), &input);
    let all_windows = vec!["w00".into(), "w01".into()];
    let excluded = BTreeSet::new();
    let mut panel = Results::new();
    for l in UiLang::ALL {
        for (width, probability) in [(350., false), (960., true), (1400., false)] {
            panel.probability = probability;
            panel.window_histograms = width > 350.;
            panel.selected_window = (width > 350.).then(|| "w00".into());
            panel.zoom_x = (width > 960.).then_some((0.2, 2.8));
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 920.),
                )),
                ..Default::default()
            };
            let req = ResultsInput {
                profile: &input,
                histograms: &hists,
                mbar: (width > 350.).then_some(&mb),
                analytic: (width > 350.).then_some(&reference),
                baseline: (width > 350.).then_some(&baseline),
                all_windows: &all_windows,
                excluded: &excluded,
            };
            let mut output = ctx.run_ui(raw, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    panel.show(ui, l, &req);
                });
            });
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(output.platform_output.accesskit_update.is_some());
        }
    }
}

#[test]
fn bin_filters_sorting_baseline_and_reconcile_work() {
    let input = profile();
    let mb = json!({"bins":[
        {"center":0.5,"count":2,"free_energy_kbt":0.0,"probability":0.6,"kish_ess":12.0},
        {"center":1.5,"count":0,"free_energy_kbt":null,"probability":0.0,"kish_ess":0.0},
        {"center":2.5,"count":40,"free_energy_kbt":0.4,"probability":0.4,"kish_ess":35.0}
    ]});
    let bins = collect_bins(&input, &mb, &Value::Null);
    assert_eq!(
        tables::filtered_sorted_bins(
            &bins,
            tables::BinFilter::Unsampled,
            (tables::BinSortCol::Center, true),
            true,
            true
        ),
        vec![1]
    );
    assert_eq!(
        tables::filtered_sorted_bins(
            &bins,
            tables::BinFilter::SingleWindow,
            (tables::BinSortCol::Center, true),
            true,
            true
        ),
        vec![0]
    );
    assert_eq!(
        tables::filtered_sorted_bins(
            &bins,
            tables::BinFilter::MissingCi,
            (tables::BinSortCol::Center, true),
            true,
            true
        ),
        vec![2]
    );
    assert_eq!(
        tables::filtered_sorted_bins(
            &bins,
            tables::BinFilter::LowEss,
            (tables::BinSortCol::Center, true),
            true,
            true
        ),
        vec![0]
    );
    assert_eq!(
        tables::filtered_sorted_bins(
            &bins,
            tables::BinFilter::Flagged,
            (tables::BinSortCol::Count, false),
            true,
            true
        ),
        vec![2, 0, 1]
    );

    let base = Baseline::from_profile("Base".into(), &input);
    assert_eq!(base.value_at(0.5, false), Some(0.0));
    assert_eq!(base.value_at(1.5, false), None);
    assert_eq!(base.value_at(2.5, true), Some(0.4));

    let mut res = Results::new();
    res.cursor = 2;
    res.anchor = Some(0);
    res.probability = true;
    res.window_histograms = true;
    res.selected_window = Some("w00".into());
    res.zoom_x = Some((0.4, 2.6));
    res.reconcile(Some(&input), &input);
    assert_eq!(res.cursor, 2);
    assert_eq!(res.anchor, Some(0));
    assert!(res.probability);
    assert!(res.window_histograms);
    assert_eq!(res.selected_window.as_deref(), Some("w00"));
    assert_eq!(res.zoom_x, Some((0.4, 2.6)));
    res.ensure_cv_visible(0.1, (0.0, 3.0));
    assert!(res.zoom_x.unwrap().0 <= 0.1);
    res.reset_view();
    assert!(!res.is_zoomed());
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
                    let req = ResultsInput {
                        profile: &input,
                        histograms: &[],
                        mbar: None,
                        analytic: None,
                        baseline: None,
                        all_windows: &[],
                        excluded: &BTreeSet::new(),
                    };
                    panel.show(ui, UiLang::En, &req);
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

#[test]
fn overlays_and_deltas_require_matching_known_coordinate_units() {
    let profile = profile();
    let base = Baseline::from_profile("reference".into(), &profile);
    for unit in [
        json!("angstrom"),
        json!("reduced"),
        json!("1"),
        Value::Null,
        json!("nm"),
    ] {
        let mut current = profile.clone();
        current["unit"] = unit.clone();
        let input = ResultsInput {
            profile: &current,
            histograms: &[],
            mbar: None,
            analytic: None,
            baseline: Some(&base),
            all_windows: &[],
            excluded: &BTreeSet::new(),
        };
        assert_eq!(input.comparable_baseline().is_some(), unit == "nm");
        assert!(
            input.baseline.is_some(),
            "keep the pin when switching units"
        );
    }
}
