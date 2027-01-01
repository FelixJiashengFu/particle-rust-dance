//! Hand off the committed live frame and update the picker after a successful switch.
use super::*;
use crate::app_state::StudioState;
use crate::studio::engines::{EngineChoice, DEMO};
use crate::studio::input::reload_simulation_from_yaml;
use crate::ui::engine_picker::{self, label};
use hive_core::{GpuStatsOut, ParticleSnapshot};
use hive_gpu::GpuSimulation;

#[cfg(test)]
mod tests;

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
            self.engines.batch_limit = 1;
            state.set_status(lang.tr(Msg::EngineRestored), false);
        }
        false
    }
}

#[derive(Default)]
pub(super) struct Controls {
    dialogs: crate::ui::file_dialog::AsyncDialogRunner<()>,
    batch_limit: u32,
}

impl Controls {
    pub(super) fn handle(
        &mut self,
        ctx: &egui::Context,
        session: &mut StudioSession<GpuSimHandle>,
    ) {
        engine_picker::settings(ctx, &mut session.state, &mut self.dialogs);
        if std::mem::take(&mut session.state.chrome.engine.demo)
            && !session.state.yaml.is_dirty()
            && !session.state.runtime.is_recording()
            && reload_simulation_from_yaml(session, DEMO, None, None, true)
        {
            session.io.invalidate_trajectory_loads();
            session.state.chrome.engine.count =
                session.state.sim.effective_config().simulation.count;
            ctx.request_repaint();
        }
        let state = &mut session.state;
        let picker = &mut state.chrome.engine;
        // F8 is a live handover, never a reload. Ignore repeats, text entry,
        // modal windows, replay, and a provider that is still connecting.
        if !picker.open
            && picker.connecting.is_none()
            && picker.requested.is_none()
            && !state.sim.is_replaying()
            && !state.runtime.has_gpu_fault()
            && matches!(picker.active, EngineChoice::Native | EngineChoice::Cuda)
            && !egui::Popup::is_any_open(ctx)
            && ctx.memory(|m| m.top_modal_layer().is_none() && m.focused().is_none())
            && ctx.input_mut(|i| {
                i.events.iter().any(|e| {
                    matches!(e, egui::Event::Key {
                    key: egui::Key::F8, pressed: true, repeat: false, modifiers, ..
                } if modifiers.is_none())
                }) && i.consume_key(egui::Modifiers::NONE, egui::Key::F8)
            })
        {
            picker.requested = Some(if picker.active == EngineChoice::Native {
                EngineChoice::Cuda
            } else {
                EngineChoice::Native
            });
        }
        let pending = picker.connecting.take();
        let Some(choice) = pending.or_else(|| picker.requested.take()) else {
            return;
        };
        if (pending.is_some() && !picker.open)
            || state.sim.is_replaying()
            || state.runtime.has_gpu_fault()
        {
            if let Err(err) = session.sim.cancel_connection() {
                session.sim.report_lock_error(state, &err);
            }
            ctx.request_repaint();
            return;
        }
        let lang = state.chrome.lang;
        let panel = &mut state.chrome.engine;
        match session
            .sim
            .select_interactive(choice, panel.python.as_deref())
        {
            Ok(false) => {
                panel.connecting = Some(choice);
                panel.open = true;
                ctx.request_repaint_after(std::time::Duration::from_millis(30));
                return;
            }
            Ok(true) => {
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
}

impl StudioApp {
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
                        passes.min(self.engines.batch_limit.max(1))
                    };
                    let start = std::time::Instant::now();
                    let external = self.session.state.chrome.engine.active.external();
                    let result = if external {
                        self.session.sim.interactive_external(passes)
                    } else {
                        self.session.sim.step(passes).map(|()| passes)
                    };
                    match result {
                        Ok(0) => self.engines.batch_limit = 1,
                        Ok(completed) => {
                            if !native {
                                let budget = if external { 0.012 } else { 0.025 };
                                let target =
                                    completed as f64 * budget / start.elapsed().as_secs_f64();
                                self.engines.batch_limit = (target as u32)
                                    .clamp(1, (completed * 2).min(MAX_PASSES_PER_FRAME));
                            }
                            passes_executed = completed;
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
