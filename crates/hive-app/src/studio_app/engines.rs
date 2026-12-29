//! Hand off the committed live frame and update the picker after a successful switch.
use super::*;
use crate::app_state::StudioState;
use crate::studio::engines::{EngineChoice, DEMO};
use crate::studio::input::reload_simulation_from_yaml;
use crate::ui::engine_picker::{self, label};
use hive_core::{GpuStatsOut, ParticleSnapshot};
use hive_gpu::GpuSimulation;

pub(super) fn startup(
    state: &mut StudioState,
    gpu: GpuSimulation,
    snap: ParticleSnapshot,
    choice: EngineChoice,
) -> Result<(GpuSimHandle, ParticleSnapshot, GpuStatsOut)> {
    gpu.watch_device();
    let sim = GpuSimHandle::new(gpu);
    let engine = &mut state.chrome.engine;
    engine.python = std::env::var_os("PARTICLE_DANCE_PYTHON")
        .or_else(|| std::env::var_os("HIVE_GUI_PYTHON"))
        .map(PathBuf::from)
        .filter(|path| path.is_absolute());
    let (snap, stats) = if choice == EngineChoice::Native {
        (
            snap,
            sim.with_sim("initial stats", |s| s.readback_stats())??,
        )
    } else {
        sim.select_engine(choice, engine.python.as_deref())?;
        sim.with_sim("initial frame", |s| s.readback_snapshot_with_stats())??
    };
    (engine.active, engine.provider, _) = sim.engine_status()?;
    engine.count = snap.len() as u32;
    log::info!("Studio engine {:?} ({})", engine.active, engine.provider);
    Ok((sim, snap, stats))
}

impl StudioApp {
    /// A reset, incompatible edit or failed worker can return a run to the native engine.
    /// Publish this change before the next step, even while the run is paused.
    fn sync_engine(&mut self) -> bool {
        let state = &mut self.session.state;
        let Ok((active, provider, problem)) = self.session.sim.engine_status() else {
            return false;
        };
        let previous = state.chrome.engine.active;
        state.chrome.engine.active = active;
        state.chrome.engine.provider = provider;
        let lang = state.chrome.lang;
        if let Some(detail) = problem {
            state.sim.pause();
            state.set_status(format!("{} {detail}", lang.tr(Msg::EnginePaused)), true);
            return true;
        }
        if active != previous {
            self.batch_limit = 1;
            state.set_status(lang.tr(Msg::EngineRestored), false);
        }
        false
    }

    pub(super) fn handle_engine_picker(&mut self, ctx: &egui::Context) {
        let session = &mut self.session;
        engine_picker::settings(ctx, &mut session.state, &mut self.engine_dialog);
        if std::mem::take(&mut session.state.chrome.engine.demo)
            && !session.state.yaml.is_dirty()
            && !session.state.runtime.is_recording()
            && reload_simulation_from_yaml(session, DEMO, None, None, true)
        {
            session.io.invalidate_trajectory_loads();
            session.state.chrome.engine.count =
                session.state.sim.effective_config().simulation.count;
            session.state.sim.pause();
            ctx.request_repaint();
        }
        let state = &mut session.state;
        let Some(choice) = state.chrome.engine.requested.take() else {
            return;
        };
        if state.sim.is_replaying() || state.runtime.has_gpu_fault() {
            return;
        }
        let lang = state.chrome.lang;
        let panel = &mut state.chrome.engine;
        match session.sim.select_engine(choice, panel.python.as_deref()) {
            Ok(()) => {
                panel.active = choice;
                panel.open = false;
                panel.target = None;
                panel.error = None;
                if let Ok((_, provider, _)) = session.sim.engine_status() {
                    panel.provider = provider;
                }
                state.tool.clear_brush_actuation();
                self.batch_limit = 1;
                state.timing.reset_sims_per_sec();
                state.timing.reset_frame_timer();
                if let Ok(Ok((snap, stats))) = session
                    .sim
                    .with_sim("transferred frame", |s| s.readback_snapshot_with_stats())
                {
                    session.analytics.record_committed_step(snap.step);
                    session.analytics.set_cached_snapshot(Arc::new(snap));
                    session.analytics.last_stats = stats;
                }
                log::info!(
                    "Studio engine changed to {:?} ({})",
                    choice,
                    state.chrome.engine.provider
                );
                state.notify(
                    format!("{} · {}", lang.tr(Msg::EngineTitle), label(choice, lang)),
                    ToastKind::Success,
                );
            }
            Err(err) => {
                panel.target = Some(choice);
                panel.open = true;
                panel.error = Some(format!("{} · {err:#}", label(choice, lang)));
            }
        }
        ctx.request_repaint();
    }

    pub(super) fn step_simulation(&mut self, ctx: &egui::Context) -> (u64, f64, usize) {
        let mut passes_executed = 0u32;
        self.sync_engine();
        if !self.session.state.sim.paused
            && !self.session.state.runtime.has_gpu_fault()
            && !self.session.state.chrome.engine.open
        {
            match self.session.state.sim.playback_mode() {
                PlaybackMode::Live => {
                    if self.session.state.sim.annealing_enabled
                        && self.session.state.sim.annealing_stages_dirty
                    {
                        sync_overrides_to_gpu(&mut self.session.state, &self.session.sim);
                    }
                    let passes = self
                        .session
                        .state
                        .sim
                        .effective_config()
                        .simulation
                        .passes_per_frame
                        .clamp(1, MAX_PASSES_PER_FRAME);
                    // Synchronous CPU and external work must yield to input between batches.
                    let native = self.session.state.chrome.engine.active == EngineChoice::Native;
                    let passes = if native {
                        passes
                    } else {
                        passes.min(self.batch_limit)
                    };
                    let start = std::time::Instant::now();
                    match self.session.sim.step(passes) {
                        Ok(()) => {
                            if !native {
                                let target = passes as f64 * 0.025 / start.elapsed().as_secs_f64();
                                self.batch_limit = (target as u32)
                                    .clamp(1, (passes * 2).min(MAX_PASSES_PER_FRAME));
                            }
                            passes_executed = passes;
                        }
                        Err(err) => self
                            .session
                            .sim
                            .report_lock_error(&mut self.session.state, &err),
                    }
                }
                // Replay walks the buffered frames; the live run is not advanced.
                PlaybackMode::Replay => replay::tick_replay(
                    &mut self.session.state,
                    &self.session.sim,
                    &mut self.session.analytics,
                ),
            }
            ctx.request_repaint();
        }
        if self.sync_engine() {
            passes_executed = 0;
        }
        if self.session.state.record_frame_timing(passes_executed) {
            sync_overrides_to_gpu(&mut self.session.state, &self.session.sim);
        }
        self.session.sim.report_gpu_fault(&mut self.session.state);
        match self.session.sim.telemetry_counters() {
            Ok(counters) => {
                self.session.state.chrome.engine.count = counters.2 as u32;
                counters
            }
            Err(err) => {
                self.session
                    .sim
                    .report_lock_error(&mut self.session.state, &err);
                (0, 0.0, 0)
            }
        }
    }
}
