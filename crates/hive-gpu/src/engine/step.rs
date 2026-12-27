//! Runs steps in batches: their uniforms, samples, volume moves and submissions.

use hive_core::{IntegratorMode, ParticleGpu, SimUniformsGpu, ThermostatMode};

use crate::compute::BATCH_UNIFORM_SLOTS;

use super::dynamics::{rescales, searches};
use super::series::{Recorder, SampledBatch};
use super::GpuSimulation;

pub(super) struct StepPlan {
    pub(super) part_wg: u32,
    pub(super) p_bytes: u64,
    pub(super) a_bytes: u64,
    pub(super) need_local: bool,
    pub(super) sw_enabled: bool,
    pub(super) need_thermostat: bool,
    pub(super) need_thermostat_stats: bool,
    pub(super) rescales: bool,
    pub(super) searches: bool,
    pub(super) has_rxns: bool,
    pub(super) can_mutate_species: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SubstepStatsSchedule {
    pub(super) reduce_before_thermostat: bool,
    pub(super) compute_thermostat_scale: bool,
    pub(super) reduce_after_thermostat: bool,
}

#[inline]
pub(super) fn is_final_substep(remaining: u32, chunk: u32, substep_idx: u32) -> bool {
    remaining == chunk && substep_idx + 1 == chunk
}

#[inline]
pub(super) fn substep_stats_schedule(
    need_thermostat: bool,
    need_thermostat_stats: bool,
    final_substep: bool,
) -> SubstepStatsSchedule {
    SubstepStatsSchedule {
        reduce_before_thermostat: need_thermostat_stats || (!need_thermostat && final_substep),
        compute_thermostat_scale: need_thermostat_stats,
        reduce_after_thermostat: need_thermostat && final_substep,
    }
}

impl GpuSimulation {
    pub(super) fn prepare_step_plan(&self) -> StepPlan {
        let integrator = self.effective_config.simulation.integrator;
        let thermostat = self.effective_config.simulation.thermostat;
        let need_thermostat =
            integrator == IntegratorMode::VelocityVerlet && thermostat != ThermostatMode::None;
        // The global thermostats read the reduced kinetic energy every substep; otherwise
        // the stats reduction runs once, on the final substep, where readbacks see it.
        let need_thermostat_stats = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen
                    | ThermostatMode::NoseHoover
                    | ThermostatMode::VelocityRescale
            );
        let has_rxns = !self.effective_config.reactions.is_empty();
        StepPlan {
            part_wg: self.particle_count.div_ceil(64).max(1),
            p_bytes: (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64),
            a_bytes: self.aux_bytes(),
            need_local: self.effective_config.requires_local_count(),
            sw_enabled: self.effective_config.has_stillinger_weber(),
            need_thermostat,
            need_thermostat_stats,
            rescales: rescales(&self.effective_config),
            searches: searches(&self.effective_config),
            has_rxns,
            can_mutate_species: has_rxns || self.has_convert_to,
        }
    }

    fn upload_step_chunk_uniforms(&mut self, chunk: u32) {
        let stride = self.buffers.uniform_stride as usize;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>();
        let required_len = BATCH_UNIFORM_SLOTS * stride;
        if self.ring_staging.len() != required_len {
            self.ring_staging.resize(required_len, 0);
        }
        for i in 0..chunk {
            let u = self.build_step_uniforms(self.step_count + i as u64);
            let off = (i as usize) * stride;
            self.ring_staging[off..off + sim_u_sz].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.queue.write_buffer(
            &self.buffers.uniform_ring,
            0,
            &self.ring_staging[..(chunk as usize) * stride],
        );
    }

    /// Encodes `chunk` steps and returns those with a sample. The last step ends with the totals if
    /// `until_stats` steps are then done.
    fn encode_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        chunk: u32,
        until_stats: u32,
        recorder: Option<&dyn Recorder>,
    ) -> Vec<u64> {
        if self.uses_list() {
            return self.encode_listed_batch(encoder, plan, chunk, until_stats, recorder);
        }
        let mut sampled = Vec::new();
        for i in 0..chunk {
            let dyn_off = i * (self.buffers.uniform_stride as u32);
            let step = self.step_count + i as u64;
            let due = recorder.filter(|r| r.is_due(step + 1));
            self.encode_substep(
                encoder,
                plan,
                dyn_off,
                step,
                is_final_substep(until_stats, chunk, i)
                    || due.is_some_and(|recorder| recorder.needs_stats()),
            );
            if let Some(recorder) = due {
                recorder.encode(self, encoder, step, dyn_off);
                sampled.push(step);
            }
        }
        self.grid_dirty = false;
        self.local_count_fresh = plan.need_local;
        sampled
    }

    /// Advances the simulation by `passes` physics timesteps on the GPU. After an error it does
    /// nothing, and the next readback returns that error; see [`Self::fault`].
    pub fn step(&mut self, passes: u32) {
        // The log has the error already.
        let _ = self.advance(passes, None);
    }

    /// The plan for `passes` steps, or `None` if they need no work on the GPU.
    fn plan_advance(&mut self, passes: u32, recording: bool) -> anyhow::Result<Option<StepPlan>> {
        if passes == 0 {
            return Ok(None);
        }
        let idle = self.particle_count == 0 || (!recording && self.search_is_over(passes)?);
        if idle {
            let dt = self.effective_config.simulation.dt as f64;
            self.step_count = self.step_count.saturating_add(passes as u64);
            self.sim_time += dt * (passes as f64);
            return Ok(None);
        }
        self.prepare_dynamics();
        Ok(Some(self.prepare_step_plan()))
    }

    pub(super) fn advance(
        &mut self,
        passes: u32,
        mut recorder: Option<&mut dyn Recorder>,
    ) -> anyhow::Result<()> {
        let Some(plan) = self.plan_advance(passes, recorder.is_some())? else {
            return Ok(());
        };
        let dt = self.effective_config.simulation.dt as f64;
        let barostat = self.active_barostat();
        let stride = self.buffers.uniform_stride;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;

        // Samples are read while the next batch runs.
        let mut unread: Option<SampledBatch> = None;
        let start_time = self.sim_time;
        let mut remaining = passes;
        while remaining > 0 {
            if let Err(err) = self.pacer.make_room(&self.device) {
                self.health.record(&err);
            }
            self.health.ensure_sound()?;
            self.adapt_list_rows();
            let mut chunk = remaining.min(self.pacer.steps());
            // A volume move changes the uniforms of every later step, so the batch ends there.
            let mut volume_move = None;
            if let Some(active) = &barostat {
                let until_due = active.barostat.steps_until_due(self.step_count);
                if until_due <= u64::from(chunk) {
                    chunk = until_due as u32;
                    volume_move = Some(active);
                }
            }
            // Statistics are reduced on the last step of the call and before a volume move.
            let until_stats = if volume_move.is_some() {
                chunk
            } else {
                remaining
            };
            self.upload_step_chunk_uniforms(chunk);

            let mut encoder = self.device.create_command_encoder(&Default::default());
            if self.forces_dirty {
                self.encode_pre_step_force_refresh(&mut encoder, &plan);
            }
            let sampled = self.encode_batch(
                &mut encoder,
                &plan,
                chunk,
                until_stats,
                recorder
                    .as_deref()
                    .map(|recorder| recorder as &dyn Recorder),
            );

            self.health.ensure_sound()?;
            let last_off = ((chunk - 1) as u64) * stride;
            encoder.copy_buffer_to_buffer(
                &self.buffers.uniform_ring,
                last_off,
                &self.buffers.uniform_static,
                0,
                sim_u_sz,
            );

            self.health
                .encode_steps(&mut encoder, &self.buffers.particles_a, chunk);
            if let Some(recorder) = recorder.as_ref().filter(|_| !sampled.is_empty()) {
                recorder.finish_batch(self, &mut encoder);
            }
            self.encode_row_probe(&mut encoder);
            let submission = self.health.submit_batch(&self.queue, encoder.finish());
            if let Some(list) = &mut self.list {
                list.probe.submitted();
            }
            self.pacer.submitted(&self.queue, submission.clone(), chunk);
            self.step_count = self.step_count.saturating_add(chunk as u64);
            remaining -= chunk;
            // One product instead of a sum over batches, whose lengths differ between runs.
            self.sim_time = start_time + dt * f64::from(passes - remaining);
            self.invalidate_visual_cache(false);
            if let Some(recorder) = recorder.as_mut().filter(|_| !sampled.is_empty()) {
                let batch = SampledBatch {
                    steps: sampled,
                    box_size: self.effective_config.simulation.size,
                    staging: recorder.swap(),
                    submission,
                    steps_submitted: self.health.submitted(),
                };
                if let Some(previous) = unread.replace(batch) {
                    recorder.collect(self, previous)?;
                }
            }
            if let Some(active) = volume_move {
                self.try_volume_move(&plan, active);
            }
        }
        match (recorder, unread) {
            (Some(recorder), Some(last)) => recorder.collect(self, last),
            _ => Ok(()),
        }
    }
}
