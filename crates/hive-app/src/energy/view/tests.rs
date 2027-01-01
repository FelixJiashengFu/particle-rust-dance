use super::*;
use std::time::Instant;

fn finish(panel: &mut Panel, ctx: &egui::Context, lang: UiLang) {
    let start = Instant::now();
    while panel.busy() {
        panel.poll(ctx, lang);
        assert!(
            start.elapsed() < Duration::from_secs(12),
            "Energy Lab worker did not finish"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn run_frame(
    panel: &mut Panel,
    ctx: &egui::Context,
    lang: &mut UiLang,
    size: (f32, f32),
) -> egui::FullOutput {
    let mut focus = ModalFocusState::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(size.0, size.1),
        )),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        assert!(!panel.show(ui, lang, &mut focus));
    });
    output.textures_delta.clear();
    output
}

fn rendered_text(output: &egui::FullOutput) -> String {
    let mut out = String::new();
    for clipped in &output.shapes {
        collect_shape_text(&clipped.shape, &mut out);
    }
    out
}

fn collect_shape_text(shape: &egui::Shape, out: &mut String) {
    match shape {
        egui::Shape::Text(text) => {
            out.push_str(text.galley.text());
            out.push('\n');
        }
        egui::Shape::Vec(shapes) => {
            for child in shapes {
                collect_shape_text(child, out);
            }
        }
        _ => {}
    }
}

#[test]
fn import_rerun_export_and_error_clear_previous_result() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Hydrogen, None, &ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert_eq!(panel.active().result.as_ref().unwrap()["synthetic"], true);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("test.csv");
    std::fs::write(
        &file,
        "condition,run_id,time_s,current_a,stack_voltage_v\nA,a,0,1,2\nA,a,60,1,2\n",
    )
    .unwrap();
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Dialog::Load,
        path: file.clone(),
    });
    panel.poll(&ctx, UiLang::Zh);
    finish(&mut panel, &ctx, UiLang::Zh);
    let study = panel.active().result.as_ref().unwrap();
    assert_eq!(study["synthetic"], false);
    let initial = study["runs"][0]["ideal_h2_mmol"].as_f64().unwrap();
    panel.active_mut().settings.cells = 3;
    assert_ne!(panel.active().settings, panel.active().applied);
    panel.run(&ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    let actual = panel.active().result.as_ref().unwrap()["runs"][0]["ideal_h2_mmol"]
        .as_f64()
        .unwrap();
    assert!((actual - 3. * initial).abs() < 1e-12);
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Dialog::Export,
        path: dir.path().to_path_buf(),
    });
    panel.poll(&ctx, UiLang::Zh);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert!(panel.active().saved.as_ref().unwrap().is_file());
    std::fs::write(&file, "invalid").unwrap();
    panel.load(file, &ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert!(
        panel.active().error.is_some()
            && panel.active().result.is_none()
            && panel.active().saved.is_none()
    );
}

#[test]
fn full_screen_workspace_draws_all_modes_and_languages() {
    for mode in Mode::ALL {
        let ctx = egui::Context::default();
        let mut panel = Panel::new(mode, None, &ctx);
        finish(&mut panel, &ctx, UiLang::En);
        assert!(panel.active().result.is_some());
        for mut lang in UiLang::ALL {
            for size in [(960., 620.), (1480., 920.)] {
                let output = run_frame(&mut panel, &ctx, &mut lang, size);
                assert!(!output.shapes.is_empty());
            }
        }
    }
}

#[test]
fn switching_tabs_preserves_csv_settings_results_and_display_filters() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Hydrogen, None, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    let dir = tempfile::tempdir().unwrap();
    let h_file = dir.path().join("custom_h2.csv");
    std::fs::write(
        &h_file,
        "condition,run_id,time_s,current_a,stack_voltage_v\n\
         CondA,r1,0,1.0,2.0\nCondA,r1,60,1.0,2.0\n\
         CondB,r2,0,2.0,2.0\nCondB,r2,60,2.0,2.0\n",
    )
    .unwrap();
    panel.load(h_file.clone(), &ctx);
    finish(&mut panel, &ctx, UiLang::En);
    panel.active_mut().settings.cells = 5;
    panel.run(&ctx);
    finish(&mut panel, &ctx, UiLang::En);
    panel.active_mut().display.condition = Some("CondA".into());
    panel.active_mut().display.selected_traces.insert(0);

    // Switch to Battery tab and verify it loads independently.
    panel.select_mode(Mode::Battery, &ctx);
    finish(&mut panel, &ctx, UiLang::En);
    assert_eq!(panel.mode, Mode::Battery);
    assert!(panel.active().result.is_some());
    assert!(panel.active().source.is_none());

    // Switch back to Hydrogen and verify all state was preserved.
    panel.select_mode(Mode::Hydrogen, &ctx);
    assert_eq!(panel.mode, Mode::Hydrogen);
    assert_eq!(panel.active().source.as_ref(), Some(&h_file));
    assert_eq!(panel.active().settings.cells, 5);
    assert_eq!(panel.active().applied.cells, 5);
    assert!(panel.active().result.is_some());
    assert_eq!(panel.active().display.condition.as_deref(), Some("CondA"));
    assert!(panel.active().display.selected_traces.contains(&0));
}

#[test]
fn battery_survival_metric_builds_step_curve_and_renders_both_languages() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Battery, None, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    let metrics = plot::metrics(Mode::Battery, UiLang::En);
    let survival_idx = metrics
        .iter()
        .position(|(k, _)| *k == "survival_pct")
        .expect("Battery metrics should include survival_pct");
    panel.active_mut().display.metric = survival_idx;

    let data = panel.active().result.as_ref().unwrap();
    let cond = &data["conditions"][0];
    let (steps, obs) = plot::survival_step_points(cond["series"].as_array().unwrap());
    assert!(!obs.is_empty());
    if obs.len() >= 2 {
        // Horizontal-then-vertical step adds intermediate [x_k, y_{k-1}] points.
        assert_eq!(steps.len(), 2 * obs.len() - 1);
        assert_eq!(steps[1][0], obs[1][0]);
        assert_eq!(steps[1][1], obs[0][1]);
    }

    for mut lang in [UiLang::En, UiLang::Zh] {
        let output = run_frame(&mut panel, &ctx, &mut lang, (1280., 800.));
        let text = rendered_text(&output);
        assert!(text.contains(lang.tr(Msg::EnergySurvival)));
    }
}

#[test]
fn table_sorting_filtering_pagination_and_row_selection() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Her, None, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    // Build a 120-row HER dataset to test sorting, filtering, pagination past 100, and >12 cap.
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("her_120.csv");
    let mut csv = String::from(
        "condition,site_id,reference_id,slab_ev,slab_h_ev,h2_ev,delta_zpe_ev,t_delta_s_ev,other_ev,uncertainty_ev\n",
    );
    for i in 0..120 {
        let cond = if i % 2 == 0 { "Pt111" } else { "MoS2" };
        let slab_h = -103.0 + (i as f64 - 60.0) * 0.01;
        csv.push_str(&format!(
            "{cond},site_{i:03},ref-298K,-100.0,{slab_h:.3},-6.0,0.04,-0.20,0.0,0.05\n"
        ));
    }
    std::fs::write(&file, csv).unwrap();
    panel.load(file, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    assert_eq!(plot::max_traces(Mode::Her), 24);
    assert_eq!(plot::max_traces(Mode::Hydrogen), 32);

    let data = panel.active().result.as_ref().unwrap().clone();
    let rows = data["sites"].as_array().unwrap();
    assert_eq!(rows.len(), 120);

    // Test numeric sorting with nulls last in both ascending and descending order.
    let mut vals = [
        serde_json::json!(2.0),
        serde_json::Value::Null,
        serde_json::json!(-1.5),
        serde_json::json!(0.5),
    ];
    vals.sort_by(|a, b| table::compare_values(a, b, true));
    assert_eq!(vals[0], serde_json::json!(-1.5));
    assert_eq!(vals[3], serde_json::Value::Null);
    vals.sort_by(|a, b| table::compare_values(a, b, false));
    assert_eq!(vals[0], serde_json::json!(2.0));
    assert_eq!(vals[3], serde_json::Value::Null);

    // Test pagination past row 100 (page 2 holds rows 100..120 with PAGE_SIZE = 50).
    let row_100_site = rows[100]["site_id"].as_str().unwrap().to_owned();
    panel.active_mut().display.table.page = 2;
    let mut lang = UiLang::En;
    let output = run_frame(&mut panel, &ctx, &mut lang, (1480., 920.));
    let text = rendered_text(&output);
    assert!(text.contains("101–120 / 120"));
    assert!(text.contains(&row_100_site));

    // Test text filtering narrows visible rows to just row 100 and hides pager.
    panel.active_mut().display.table.filter_text = row_100_site.clone();
    let cols = results::columns_for_test(Mode::Her, UiLang::En, false, false);
    let filtered =
        table::visible_indices(rows, &cols, UiLang::En, None, &panel.active().display.table);
    assert_eq!(filtered, vec![100]);
    let output = run_frame(&mut panel, &ctx, &mut lang, (1480., 920.));
    let text = rendered_text(&output);
    assert!(text.contains(&row_100_site));
    assert!(!text.contains("101–120 / 120"));

    // Test column sorting ascending and descending on delta_g_ev.
    panel.active_mut().display.table.filter_text.clear();
    panel.active_mut().display.table.toggle_sort("delta_g_ev");
    let asc = table::visible_indices(rows, &cols, UiLang::En, None, &panel.active().display.table);
    assert!(
        rows[asc[0]]["delta_g_ev"].as_f64().unwrap()
            <= rows[asc[119]]["delta_g_ev"].as_f64().unwrap()
    );
    panel.active_mut().display.table.toggle_sort("delta_g_ev");
    let desc = table::visible_indices(rows, &cols, UiLang::En, None, &panel.active().display.table);
    assert!(
        rows[desc[0]]["delta_g_ev"].as_f64().unwrap()
            >= rows[desc[119]]["delta_g_ev"].as_f64().unwrap()
    );

    // Test row selection toggle isolates trace in display state.
    panel.active_mut().display.selected_traces.insert(119);
    assert!(panel.active().display.selected_traces.contains(&119));
    let output = run_frame(&mut panel, &ctx, &mut lang, (1480., 920.));
    assert!(!output.shapes.is_empty());
}

#[test]
fn transport_preview_recovers_from_out_of_range_lag_window() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Transport, None, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    // Custom Transport CSV with lag times in [0.05, 0.80], outside default [1.0, 4.0].
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("short_lag.csv");
    let mut csv = String::from(
        "lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,\
         collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag\n",
    );
    for i in 1..=16 {
        let t = i as f64 * 0.05;
        let c = 0.8 * t;
        let s = 1.2 * t;
        csv.push_str(&format!(
            "{i},{t:.4},{},2,2,0.5,2,{c:.6},{s:.6},{:.6},{:.12},{:.12},{:.12}\n",
            40 - i,
            c - s,
            c / s,
            c / (4. * t),
            s / (4. * t),
        ));
    }
    std::fs::write(&file, csv).unwrap();
    panel.load(file, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    assert!(panel.active().result.is_none());
    assert!(panel.active().error.is_none());
    let preview = panel
        .active()
        .preview
        .clone()
        .expect("should produce Transport preview");
    assert_eq!(preview.n_lags, 16);
    assert!((preview.min_lag - 0.05).abs() < 1e-9);
    assert!((preview.max_lag - 0.80).abs() < 1e-9);
    let (s_start, s_stop) = preview.suggested_window.expect("suggested window");

    // Verify preview UI renders in both EN and ZH with span and suggested window button.
    for mut lang in [UiLang::En, UiLang::Zh] {
        let output = run_frame(&mut panel, &ctx, &mut lang, (1280., 800.));
        let text = rendered_text(&output);
        assert!(text.contains(lang.tr(Msg::EnergyPreviewTitle)));
        assert!(text.contains(lang.tr(Msg::EnergyApplyWindow)));
    }

    // Apply suggested window and verify analysis succeeds.
    panel.active_mut().settings.start = s_start;
    panel.active_mut().settings.stop = s_stop;
    panel.run(&ctx);
    finish(&mut panel, &ctx, UiLang::En);
    assert!(panel.active().preview.is_none());
    assert!(panel.active().error.is_none());
    let study = panel.active().result.as_ref().expect("valid Transport fit");
    assert!(study["fits"][0]["n_lags"].as_u64().unwrap() >= 4);
}

mod a11y;
