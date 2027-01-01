use super::*;
use crate::energy::analyze;

fn run_accesskit_frame(
    ctx: &egui::Context,
    panel: &mut Panel,
    mut lang: UiLang,
) -> egui::accesskit::TreeUpdate {
    let mut focus = ModalFocusState::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1480., 920.),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        let _ = panel.show(ui, &mut lang, &mut focus);
    });
    out.textures_delta.clear();
    out.platform_output
        .accesskit_update
        .expect("accesskit update")
}

fn has_live_node(
    update: &egui::accesskit::TreeUpdate,
    role: egui::accesskit::Role,
    live: egui::accesskit::Live,
    expected_label: &str,
) -> bool {
    update.nodes.iter().any(|(_, node)| {
        node.role() == role
            && node.live() == Some(live)
            && node.is_live_atomic()
            && node.label() == Some(expected_label)
    })
}

#[test]
fn energy_trace_combo_box_exposes_visible_label_and_accesskit_name() {
    for lang in [UiLang::En, UiLang::Zh] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut panel = Panel::new(Mode::Hydrogen, None, &ctx);
        finish(&mut panel, &ctx, lang);
        let update = run_accesskit_frame(&ctx, &mut panel, lang);
        let expected = lang.tr(Msg::EnergyTrace);
        let (_, combo) = update
            .nodes
            .iter()
            .find(|(_, n)| {
                n.role() == egui::accesskit::Role::ComboBox && n.label() == Some(expected)
            })
            .expect("energy-trace ComboBox node");
        assert_eq!(combo.label(), Some(expected));
        assert!(!combo.labelled_by().is_empty());
        let linked = combo.labelled_by().iter().any(|id| {
            update
                .nodes
                .iter()
                .find(|(nid, _)| nid == id)
                .and_then(|(_, n)| n.value().or_else(|| n.label()))
                == Some(expected)
        });
        assert!(linked, "ComboBox labelled_by must resolve to {expected}");
    }
}

#[test]
fn dynamic_status_and_error_notices_emit_accesskit_live_regions() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut panel = Panel::new(Mode::Hydrogen, None, &ctx);
    finish(&mut panel, &ctx, UiLang::En);

    // Busy spinner status (polite).
    let (_tx, rx) = mpsc::channel();
    panel.active_mut().task = Some(rx);
    let busy_update = run_accesskit_frame(&ctx, &mut panel, UiLang::En);
    assert!(has_live_node(
        &busy_update,
        egui::accesskit::Role::Status,
        egui::accesskit::Live::Polite,
        UiLang::En.tr(Msg::Running),
    ));
    panel.active_mut().task = None;

    // Export-saved path (polite), pending-changes warning (polite), and error banner (assertive).
    let saved_path = "/tmp/energy-out/index.html";
    let err_msg = "Invalid CSV header";
    panel.active_mut().saved = Some(PathBuf::from(saved_path));
    panel.active_mut().settings.cells = panel.active().applied.cells + 1;
    panel.active_mut().error = Some(err_msg.to_owned());
    let notice_update = run_accesskit_frame(&ctx, &mut panel, UiLang::En);
    assert!(has_live_node(
        &notice_update,
        egui::accesskit::Role::Status,
        egui::accesskit::Live::Polite,
        saved_path,
    ));
    assert!(has_live_node(
        &notice_update,
        egui::accesskit::Role::Status,
        egui::accesskit::Live::Polite,
        UiLang::En.tr(Msg::EnergyPending),
    ));
    assert!(has_live_node(
        &notice_update,
        egui::accesskit::Role::Alert,
        egui::accesskit::Live::Assertive,
        err_msg,
    ));
}

#[test]
fn empty_plot_notice_emits_polite_accesskit_status_region() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("no_gas.csv");
    std::fs::write(
        &file,
        "condition,run_id,time_s,current_a,stack_voltage_v\nA,r1,0,1,2\nA,r1,60,1,2\n",
    )
    .unwrap();
    let study = analyze(Mode::Hydrogen, Some(&file), Settings::default(), UiLang::En).unwrap();
    let mut out = ctx.run_ui(Default::default(), |ui| {
        let mut display = results::Display::default();
        let mut view = plot::PlotView {
            mode: Mode::Hydrogen,
            data: &study,
            metric: ("measured_h2_mmol", UiLang::En.tr(Msg::EnergyRecovered)),
            condition: None,
            selected_traces: &mut display.selected_traces,
            selected_conditions: &mut display.selected_conditions,
            reset_view: &mut display.reset_plot,
            height: 240.,
        };
        plot::show(ui, UiLang::En, &mut view);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    assert!(has_live_node(
        &update,
        egui::accesskit::Role::Status,
        egui::accesskit::Live::Polite,
        UiLang::En.tr(Msg::EnergyEmpty),
    ));
}
