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
        center(&menu, "OpenMM");
        center(&menu, "LAMMPS");
        let sparse = center(&menu, label(EngineChoice::Sparse, lang));
        render(&ctx, &mut state, click_events(sparse));
        assert_eq!(state.chrome.engine.requested, Some(EngineChoice::Sparse));
        assert_eq!(state.chrome.engine.active, EngineChoice::Native);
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
