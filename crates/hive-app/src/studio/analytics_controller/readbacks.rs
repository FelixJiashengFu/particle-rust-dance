use super::{
    heavy_analytics_paused, AnalyticsController, AnalyticsJob, AnalyticsJobOptions, GpuStatsOut,
    StudioState, TargetedFlags,
};

impl AnalyticsController {
    /// Exports can finish ahead of the worker. Advancing the history cursor here
    /// would discard valid, as yet unprocessed thermodynamic samples.
    pub(in crate::studio) fn accepts_live_result(&self, step: u64) -> bool {
        !self.cache.is_analytics_only_bundle()
            && self.last_committed_step().is_none_or(|s| step >= s)
            && self.cache.last_heavy_step.is_none_or(|s| step >= s)
            && step >= self.last_stats_step
    }

    pub(in crate::studio) fn record_live_stats(&mut self, step: u64, stats: GpuStatsOut) {
        if self.accepts_live_result(step) {
            self.last_stats_step = step;
            self.last_stats = stats;
        }
    }

    pub(crate) fn ingest_async_readbacks(
        &mut self,
        state: &StudioState,
        polled: crate::studio::sim_backend::AsyncReadbacks,
    ) {
        let current_buf_gen = polled.buffer_generation;
        let current_epoch = polled.sim_epoch;
        if self
            .cache
            .materials_pending
            .is_some_and(|epoch| epoch != current_epoch)
        {
            self.cache.materials_pending = None;
        }

        if let Some(lp) = polled.particle {
            if lp.buffer_generation == current_buf_gen
                && Some(lp.orig_id) == state.tool.selected_orig_id
            {
                self.inspected_particle = Some(lp);
            }
        }

        if self.cache.is_analytics_only_bundle() {
            return;
        }
        if let Some(raw) = polled.snapshot {
            let stale_step = self
                .last_committed_step
                .is_some_and(|committed| raw.step <= committed);
            if raw.buffer_generation == current_buf_gen && !stale_step {
                self.record_live_stats(raw.step, raw.stats);
                if let Some(worker) = self.worker.as_ref().filter(|w| !w.is_disconnected()) {
                    let job_options = AnalyticsJobOptions {
                        order_cutoff: self.cache.rdf_order_cutoff(),
                        ..Self::build_analytics_options(state)
                    };
                    let extra_targets = TargetedFlags {
                        materials: (job_options.analytics_visible
                            && !heavy_analytics_paused(raw.particles.len()))
                        .then_some(state.analytics_sim.materials),
                        ..Default::default()
                    };
                    worker.submit(AnalyticsJob::FullSnapshot {
                        sim_epoch: current_epoch,
                        step: raw.step,
                        sim_time: raw.sim_time,
                        stats: raw.stats,
                        particles: raw.particles,
                        aux: raw.aux,
                        config: state.sim.config_in_box(raw.box_size),
                        options: job_options,
                        extra_targets,
                    });
                }
            }
        }
    }
}
