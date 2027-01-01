use super::*;
use crate::app_state::StudioState;
use crate::ui::test_support::click_events;
use egui::{Context, Pos2, RawInput, Rect, Vec2};

fn render(ctx: &Context, state: &mut StudioState, events: Vec<egui::Event>) -> egui::FullOutput {
    let mut output = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(940.0, 640.0))),
            events,
            ..Default::default()
        },
        |ui| {
            ui.set_width(310.0);
            show(ui, state);
        },
    );
    output.textures_delta.clear();
    output
}

fn center(frame: &egui::FullOutput, label: &str) -> Pos2 {
    let tree = frame.platform_output.accesskit_update.as_ref().unwrap();
    let names: Vec<_> = tree.nodes.iter().filter_map(|(_, n)| n.label()).collect();
    let rect = tree
        .nodes
        .iter()
        .find_map(|(_, n)| {
            n.label()
                .is_some_and(|l| l.contains(label))
                .then(|| n.bounds())
                .flatten()
        })
        .unwrap_or_else(|| panic!("Missing {label}: {names:?}"));
    Pos2::new(
        (rect.x0 + rect.x1) as f32 * 0.5,
        (rect.y0 + rect.y1) as f32 * 0.5,
    )
}

#[test]
fn choosing_a_cpu_engine_sends_a_request_without_faking_the_active_backend() {
    for lang in UiLang::ALL {
        let ctx = Context::default();
        ctx.enable_accesskit();
        let mut state =
            StudioState::from_yaml(crate::studio::engines::DEMO, None, None, 123, lang).unwrap();
        render(&ctx, &mut state, vec![]);
        let frame = render(&ctx, &mut state, vec![]);
        let button = center(&frame, "Particle/Dance");
        render(&ctx, &mut state, click_events(button));
        let menu = render(&ctx, &mut state, vec![]);
        center(&menu, label(EngineChoice::Cuda, lang));
        center(&menu, label(EngineChoice::Native, lang));
        center(&menu, label(EngineChoice::Auto, lang));
        center(&menu, "OpenMM");
        center(&menu, "LAMMPS");
        let sparse = center(&menu, label(EngineChoice::Sparse, lang));
        render(&ctx, &mut state, click_events(sparse));
        assert_eq!(state.chrome.engine.requested, Some(EngineChoice::Sparse));
        assert_eq!(state.chrome.engine.active, EngineChoice::Native);
    }
}

#[test]
fn auto_reports_the_localized_index_after_selection() {
    for lang in UiLang::ALL {
        let mut picker = EnginePanel {
            active: EngineChoice::Auto,
            ..Default::default()
        };
        assert_eq!(active_label(&picker, lang), label(EngineChoice::Auto, lang));
        picker.provider = AUTO_SPARSE.into();
        let sparse = active_label(&picker, lang);
        picker.provider = AUTO_GRID.into();
        let grid = active_label(&picker, lang);
        assert_ne!(sparse, grid);
        assert!(grid.starts_with(label(EngineChoice::Auto, lang)));
    }
}

#[test]
fn preferences_never_store_the_last_solver_or_request_an_external_process() {
    let mut state =
        StudioState::from_yaml(crate::studio::engines::DEMO, None, None, 1, UiLang::Zh).unwrap();
    state.chrome.engine.active = EngineChoice::Lammps;
    let prefs = crate::app_state::UiPrefs::from_state(&state);
    let mut fresh =
        StudioState::from_yaml(crate::studio::engines::DEMO, None, None, 1, UiLang::Zh).unwrap();
    prefs.apply_to(&mut fresh);
    assert_eq!(fresh.chrome.engine.active, EngineChoice::Native);
    assert!(fresh.chrome.engine.requested.is_none());
    let cli = crate::cli::GuiArgs::default();
    assert_eq!(cli.engine, EngineChoice::Native);
}

#[test]
fn external_setup_opens_on_an_incompatible_preset_without_changing_it() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::Zh).unwrap();
    state.chrome.engine.count = 2048;
    render(&ctx, &mut state, vec![]);
    let before = render(&ctx, &mut state, vec![]);
    render(
        &ctx,
        &mut state,
        click_events(center(&before, "Particle/Dance")),
    );
    let menu = render(&ctx, &mut state, vec![]);
    render(&ctx, &mut state, click_events(center(&menu, "OpenMM")));
    assert!(state.chrome.engine.open);
    assert_eq!(state.chrome.engine.target, Some(EngineChoice::Openmm));
    assert!(state.chrome.engine.requested.is_none());
    assert_eq!(
        state.sim.active_preset_id.as_deref(),
        Some("01_morse_liquids")
    );
    assert_eq!(state.chrome.engine.active, EngineChoice::Native);
}

#[test]
fn engine_requirements_explain_the_model_or_size_problem() {
    use crate::ui::i18n::Msg;
    let mut cfg = hive_core::parse_yaml_config(crate::studio::engines::DEMO).unwrap();
    let ext = EngineChoice::Lammps;
    assert_eq!(ext.check(&cfg, 8193).unwrap_err().0, Msg::EngineCountLimit);
    assert_eq!(
        EngineChoice::Direct.check(&cfg, 4097).unwrap_err().0,
        Msg::EngineDirectHint
    );
    cfg.simulation.thermostat = hive_core::ThermostatMode::Berendsen;
    assert_eq!(ext.check(&cfg, 216).unwrap_err().0, Msg::EngineNeedsNve);
    cfg.simulation.thermostat = hive_core::ThermostatMode::None;
    cfg.pairwise[0].params.remove("shiftedForceCutoff");
    assert_eq!(ext.check(&cfg, 216).unwrap_err().0, Msg::EngineCutoff);
    cfg.pairwise[0].kind = hive_core::ForceKind::Morse;
    assert_eq!(ext.check(&cfg, 216).unwrap_err().0, Msg::EnginePairRules);
}
