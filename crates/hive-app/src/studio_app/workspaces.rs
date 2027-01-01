use super::{studio_window_title, StudioApp, ViewportCommand};
use super::{SimulationBackend, StudioSession};

impl StudioApp {
    /// Workspaces suspend the Studio frame loop, preserving the simulation and replay.
    pub(super) fn show_analysis_workspace(&mut self, ui: &mut egui::Ui) -> bool {
        let ctx = ui.ctx().clone();
        let state = &mut self.session.state;
        let lang = state.chrome.lang;
        let (back, busy, conformer) = if state.runtime.umbrella_open {
            let panel = self
                .umbrella
                .get_or_insert_with(|| Box::new(crate::umbrella::Panel::new()));
            let back = panel.show(
                ui,
                &mut state.chrome.lang,
                &mut state.runtime.umbrella_focus,
            );
            let busy = panel.busy();
            let conformer = if !busy { panel.take_conformer() } else { None };
            if (back || conformer.is_some()) && !busy {
                state.runtime.close_umbrella(&ctx);
            }
            ((back || conformer.is_some()) && !busy, busy, conformer)
        } else if state.runtime.deepmd_open {
            let panel = self
                .deepmd
                .get_or_insert_with(|| Box::new(crate::deepmd::Panel::new()));
            let back = panel.show(ui, &mut state.chrome.lang, &mut state.runtime.deepmd_focus);
            if back {
                state.runtime.deepmd_open = false;
                state.runtime.deepmd_focus.on_close(&ctx);
            }
            (back, panel.busy(), None)
        } else if state.runtime.energy_open {
            let panel = self.energy.get_or_insert_with(|| {
                crate::energy::Panel::new(crate::energy::Mode::Hydrogen, None, &ctx)
            });
            let back = panel.show(ui, &mut state.chrome.lang, &mut state.runtime.energy_focus);
            if back {
                state.runtime.energy_open = false;
                state.runtime.energy_focus.on_close(&ctx);
            }
            (back, panel.busy(), None)
        } else if state.runtime.zao_open {
            let panel = self
                .zao
                .get_or_insert_with(|| crate::zao::view::Panel::new(None, None));
            let back =
                panel.show_with_focus(ui, &mut state.chrome.lang, &mut state.runtime.zao_focus);
            if back {
                state.runtime.close_zao(&ctx);
            }
            (back, panel.busy(), None)
        } else {
            return false;
        };
        if back {
            state.timing.reset_frame_timer();
            ctx.request_repaint();
        }
        if lang != state.chrome.lang {
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(state.chrome.lang).into(),
            ));
        }
        if let Some(path) = conformer {
            self.session.io.enqueue_trajectory_load(
                path,
                &ctx,
                &mut self.session.state,
                &self.session.analytics,
            );
        }
        if !busy {
            self.session.state.timing.bump_frame_count();
            self.automation.handle_automated_exit_and_screenshot(
                &ctx,
                self.session.state.timing.frame_count(),
                |_, _| anyhow::bail!("Workspace screenshot unavailable"),
            );
        }
        true
    }

    /// Entering the lab freezes the live tip. Only an explicit load replaces the GPU buffers.
    pub(super) fn show_laboratory(&mut self, ui: &mut egui::Ui) {
        use crate::lab::view::Action;
        let ctx = ui.ctx().clone();
        let has_pending_bundle = self.pending_lab_bundle.is_some();
        if !self.lab_was_open {
            self.lab_focus.on_open(&ctx);
            crate::lab::view::open_or_sync_from_studio(
                &mut self.laboratory,
                &mut self.session,
                &ctx,
                std::mem::take(&mut self.lab_demo),
                has_pending_bundle,
            );
            self.lab_was_open = true;
        }
        let lab = ensure_laboratory(
            &mut self.laboratory,
            &mut self.session,
            &ctx,
            &mut self.lab_demo,
            has_pending_bundle,
        );
        if let Some(path) = self.pending_lab_bundle.take() {
            lab.start_load_study_path(path, &ctx);
        }
        let old_lang = self.session.state.chrome.lang;
        let action = lab.show(
            ui,
            &mut self.session.state.chrome.lang,
            self.session.state.yaml.is_dirty(),
            self.lab_focus.take_pending(),
        );
        if self.session.state.chrome.lang != old_lang {
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(self.session.state.chrome.lang).into(),
            ));
        }
        if !lab.busy() {
            self.session.state.timing.bump_frame_count();
            self.automation.handle_automated_exit_and_screenshot(
                &ctx,
                self.session.state.timing.frame_count(),
                |_, _| anyhow::bail!("Laboratory window screenshot unavailable"),
            );
        }
        if let Action::Load(yaml, seed) = &action {
            if self.session.state.yaml.is_dirty() {
                return;
            }
            let prev = std::mem::replace(&mut self.session.state.sim.seed, *seed);
            if !crate::studio::input::reload_simulation_from_yaml(
                &mut self.session,
                yaml,
                None,
                None,
                true,
            ) {
                self.session.state.sim.seed = prev;
                lab.load_failed(self.session.state.chrome.lang);
                return;
            }
            self.session.io.invalidate_trajectory_loads();
            lab.mark_studio_synced(
                self.session.state.sim.effective_config(),
                self.session.state.sim.active_preset_id.as_deref(),
            );
        }
        if !matches!(action, Action::Stay) {
            self.session.state.runtime.lab_open = false;
            self.lab_was_open = false;
            self.session.state.timing.reset_frame_timer();
            self.lab_focus.on_close(&ctx);
            ctx.request_repaint();
        }
    }
}

/// Closing Materials Lab keeps the session (study, reference frame, view state) so it can be
/// resumed, but cancels any running lab job so no background work outlives the open workspace.
pub(super) fn sync_laboratory_lifecycle(
    laboratory: &mut Option<crate::lab::view::Laboratory>,
    lab_open: bool,
) {
    if !lab_open {
        if let Some(lab) = laboratory.as_mut() {
            lab.cancel_job();
        }
    }
}

pub(super) fn ensure_laboratory<'a, B: SimulationBackend>(
    laboratory: &'a mut Option<crate::lab::view::Laboratory>,
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    lab_demo: &mut bool,
    skip_prepare: bool,
) -> &'a mut crate::lab::view::Laboratory {
    if laboratory.is_none() {
        crate::lab::view::open_or_sync_from_studio(
            laboratory,
            session,
            ctx,
            std::mem::take(lab_demo),
            skip_prepare,
        );
    }
    laboratory
        .as_mut()
        .expect("open_or_sync_from_studio initializes the laboratory")
}

pub(super) fn initial_umbrella(args: &super::GuiArgs) -> Option<Box<crate::umbrella::Panel>> {
    args.landscape
        .then(|| Box::new(crate::umbrella::Panel::landscape()))
}

pub(super) fn startup_panels(
    args: &super::GuiArgs,
    state: &mut crate::app_state::StudioState,
    ctx: &egui::Context,
) -> Option<crate::energy::Panel> {
    state.runtime.lab_open |= args.lab;
    if args.umbrella || args.landscape {
        state.runtime.open_umbrella(ctx);
    }
    if args.deepmd {
        state.runtime.deepmd_open = true;
        state.runtime.deepmd_focus.on_open(ctx);
    }
    if args.zao || args.zao_bundle.is_some() {
        state.runtime.open_zao(ctx);
    }
    let mode = args.energy?;
    state.runtime.energy_focus.on_open(ctx);
    state.runtime.energy_open = true;
    Some(crate::energy::Panel::new(
        mode,
        args.energy_csv.clone(),
        ctx,
    ))
}
