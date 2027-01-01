use super::*;
use crate::ui::test_support::click_events;

struct Workbench {
    ctx: egui::Context,
    controls: Controls,
    session: StudioSession<GpuSimHandle>,
}

impl Workbench {
    fn new(python: PathBuf) -> Self {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 42, UiLang::En)
                .unwrap();
        let gpu = GpuSimulation::new_headless(state.sim.effective_config(), 42).unwrap();
        let snap = gpu.readback_snapshot().unwrap();
        let (sim, snap, stats) = startup(&mut state, gpu, snap, EngineChoice::Native).unwrap();
        state.chrome.engine.python = Some(python);
        let analytics = AnalyticsController::new(&state, snap, stats);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        Self {
            ctx,
            controls: Controls::default(),
            session: StudioSession {
                state,
                sim,
                analytics,
                camera: CameraController::new([160., 160., 1.], false),
                panels: Default::default(),
                io: Default::default(),
                palette: Default::default(),
                help_focus: Default::default(),
            },
        }
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
        let screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1100., 800.),
        ));
        let mut output = self.ctx.run_ui(
            egui::RawInput {
                screen_rect,
                events,
                ..Default::default()
            },
            |ui| {
                ui.set_width(310.);
                engine_picker::show(ui, &mut self.session.state);
                self.controls.handle(ui.ctx(), &mut self.session);
            },
        );
        output.textures_delta.clear();
        output
    }

    fn click(&mut self, name: &str) {
        self.frame(vec![]);
        let frame = self.frame(vec![]);
        let nodes = &frame
            .platform_output
            .accesskit_update
            .as_ref()
            .unwrap()
            .nodes;
        let labels: Vec<_> = nodes.iter().filter_map(|(_, n)| n.label()).collect();
        let rect = nodes
            .iter()
            .find_map(|(_, n)| {
                n.label()
                    .is_some_and(|label| label.contains(name))
                    .then(|| n.bounds())
                    .flatten()
            })
            .unwrap_or_else(|| panic!("Missing {name} in {labels:?}"));
        let center = egui::pos2(
            (rect.x0 + rect.x1) as f32 * 0.5,
            (rect.y0 + rect.y1) as f32 * 0.5,
        );
        self.frame(click_events(center));
    }

    fn await_switch(&mut self, engine: EngineChoice) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(25);
        while self.session.state.chrome.engine.connecting.is_some() {
            assert!(std::time::Instant::now() < until);
            std::thread::sleep(std::time::Duration::from_millis(10));
            self.frame(vec![]);
        }
        let panel = &self.session.state.chrome.engine;
        assert_eq!(panel.active, engine, "{:?}", panel.error);
        assert_eq!(self.session.sim.engine_status().unwrap().0, engine);
    }
}

#[test]
fn cuda_f8_ignores_auto_repeat_and_retains_identical_steps() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let mut app = Workbench::new(PathBuf::new());
    app.session.state.chrome.engine.python = None;
    let f8 = |pressed, repeat| egui::Event::Key {
        key: egui::Key::F8,
        physical_key: None,
        pressed,
        repeat,
        modifiers: egui::Modifiers::NONE,
    };
    app.frame(vec![]);
    app.session.sim.step(12).unwrap();
    app.frame(vec![f8(true, false)]);
    app.await_switch(EngineChoice::Cuda);
    assert_eq!(app.session.sim.step_count().unwrap(), 12);
    app.frame(vec![f8(true, true)]);
    app.await_switch(EngineChoice::Cuda);
    app.frame(vec![f8(false, false)]);
    app.session.sim.step(9).unwrap();
    app.frame(vec![f8(true, false)]);
    app.await_switch(EngineChoice::Native);
    assert_eq!(app.session.sim.step_count().unwrap(), 21);
}

#[test]
fn cuda_clicks_keep_the_committed_step_and_cached_snapshot_without_python() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let mut app = Workbench::new(PathBuf::new());
    app.session.state.chrome.engine.python = None;
    app.session.sim.step(11).unwrap();
    for (previous, next, step) in [
        (EngineChoice::Native, EngineChoice::Cuda, 11),
        (EngineChoice::Cuda, EngineChoice::Native, 18),
        (EngineChoice::Native, EngineChoice::Cuda, 25),
        (EngineChoice::Cuda, EngineChoice::Native, 32),
    ] {
        app.click(&format!("Engine · {}", label(previous, UiLang::En)));
        app.click(label(next, UiLang::En));
        app.await_switch(next);
        assert_eq!(app.session.sim.step_count().unwrap(), step);
        assert_eq!(
            app.session.analytics.cached_snapshot.as_ref().unwrap().step,
            step
        );
        assert!(app.session.state.chrome.engine.python.is_none());
        app.session.sim.step(7).unwrap();
    }
    assert_eq!(app.session.sim.step_count().unwrap(), 39);
}

#[test]
fn clicks_from_the_default_preset_load_the_example_and_switch_both_workers() {
    let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
        return;
    };
    let mut app = Workbench::new(path.into());
    app.click("Engine · Particle/Dance");
    app.click("OpenMM");
    assert!(app.session.state.chrome.engine.open);
    assert_eq!(app.session.sim.telemetry_counters().unwrap().2, 2048);
    app.click("Load LJ example");
    assert_eq!(app.session.sim.telemetry_counters().unwrap().2, 216);
    app.click("Switch · OpenMM");
    app.await_switch(EngineChoice::Openmm);
    app.session.sim.step(3).unwrap();
    app.click("Engine · OpenMM");
    app.click("LAMMPS");
    app.await_switch(EngineChoice::Lammps);
    app.session.sim.step(2).unwrap();
    app.click("Engine · LAMMPS");
    app.click("Particle/Dance · wgpu");
    app.await_switch(EngineChoice::Native);
    assert_eq!(app.session.sim.step_count().unwrap(), 5);
    assert_eq!(app.session.analytics.cached_snapshot.unwrap().step, 5);
}
