//! The passes of one step that searches the cells.

use super::electrostatics::Extent;
use super::step::{substep_stats_schedule, StepPlan, SubstepStatsSchedule};
use super::GpuSimulation;

/// Rounds in which particles that lost their partner look for another one in the same step. For
/// 4096 particles that all react on contact, sixteen rounds found no pair that eight had missed.
const REACTION_ROUNDS: u32 = 8;

impl GpuSimulation {
    pub(super) fn encode_pre_step_force_refresh(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
    ) {
        self.forces_dirty = false;
        #[cfg(test)]
        {
            self.pre_step_force_refreshes += 1;
        }
        if self.encode_list_refresh(encoder, true) {
            return;
        }
        if self.grid_dirty {
            self.encode_spatial_hash(encoder, 0);
            self.grid_dirty = false;
        } else {
            encoder.copy_buffer_to_buffer(
                &self.buffers.particles_a,
                0,
                &self.buffers.particles_b,
                0,
                plan.p_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.buffers.aux_a,
                0,
                &self.buffers.aux_b,
                0,
                plan.a_bytes,
            );
        }
        self.encode_force_evaluation(
            encoder,
            plan.part_wg,
            plan.need_local,
            plan.sw_enabled,
            plan.a_bytes,
        );
    }

    fn encode_thermostat_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_off: u32,
        plan: &StepPlan,
        stats_schedule: SubstepStatsSchedule,
    ) {
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("thermostat"),
                timestamp_writes: None,
            });
            self.dispatch_thermostat(&mut cpass, dyn_off, plan, stats_schedule);
        }
        if stats_schedule.reduce_after_thermostat {
            self.encode_reduce_stats(encoder, dyn_off);
        }
    }

    /// The thermostat of the configuration, for steps with and without a neighbor list.
    pub(super) fn dispatch_thermostat(
        &self,
        cpass: &mut wgpu::ComputePass<'_>,
        dyn_off: u32,
        plan: &StepPlan,
        stats_schedule: SubstepStatsSchedule,
    ) {
        if plan.rescales {
            self.dispatch_velocity_rescaling(cpass, dyn_off);
            return;
        }
        cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_off]);
        if stats_schedule.compute_thermostat_scale {
            cpass.set_pipeline(&self.pipelines.thermostat_compute_scale);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        cpass.set_pipeline(&self.pipelines.thermostat_apply);
        cpass.dispatch_workgroups(plan.part_wg, 1, 1);
    }

    /// Changes the species of the particles that react in this step. The cells must be valid.
    pub(super) fn encode_reaction_rounds(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
    ) {
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            plan.p_bytes,
        );
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reactions"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_reactions, &[dyn_off]);
            cpass.set_pipeline(&self.pipelines.zero_claims);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
            if plan.has_rxns {
                for round in 0..REACTION_ROUNDS {
                    if round > 0 {
                        cpass.set_pipeline(&self.pipelines.clear_bids);
                        cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                    }
                    cpass.set_pipeline(&self.pipelines.propose_reactions);
                    cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                    cpass.set_pipeline(&self.pipelines.apply_pair_reactions);
                    cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                }
            }
            if self.has_convert_to {
                cpass.set_pipeline(&self.pipelines.apply_convert_to);
                cpass.dispatch_workgroups(plan.part_wg, 1, 1);
            }
        }
    }

    fn encode_reaction_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
        with_stats: bool,
    ) {
        self.encode_reaction_rounds(encoder, plan, dyn_off);
        // The grid order still matches the unchanged positions. Refresh the
        // sorted force input with the new species and inverse masses.
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            plan.p_bytes,
        );
        if plan.need_local && self.effective_config.has_conservative_tersoff() {
            // Species changes leave z unchanged but invalidate dE/dz.
            let mut response = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_product_coordination"),
                timestamp_writes: None,
            });
            response.set_pipeline(&self.pipelines.local_count);
            response.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_off]);
            response.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        if let Some(density) = &self.pipelines.metal_density {
            // Each species adds its own density to all of its neighbors.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_product_density"),
                timestamp_writes: None,
            });
            pass.set_pipeline(density);
            pass.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_off]);
            pass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        if plan.sw_enabled {
            self.encode_sw_three_body_indirect(encoder, dyn_off);
        }
        let changed = Extent::Indirect(&self.buffers.reaction_claims);
        self.encode_kspace(encoder, dyn_off, changed);
        {
            let mut refresh = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_product_forces"),
                timestamp_writes: None,
            });
            refresh.set_pipeline(&self.pipelines.compute_forces_only);
            refresh.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
            refresh.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        if with_stats {
            self.encode_reduce_stats(encoder, dyn_off);
        }
    }

    /// Encodes one step. `with_stats` leaves the totals of the finished step in `stats_out`.
    pub(super) fn encode_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
        cur_step: u64,
        with_stats: bool,
    ) {
        let reaction_step = plan.can_mutate_species
            && self
                .effective_config
                .should_run_reactions_at_step(cur_step.saturating_add(1));
        let stats_schedule = substep_stats_schedule(
            plan.need_thermostat,
            plan.need_thermostat_stats,
            with_stats && !reaction_step,
        );

        // 1. Half-step / drift / BAOAB / Minimize
        if plan.searches {
            self.encode_search_step(encoder, dyn_off);
        } else {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("verlet_half"),
                timestamp_writes: None,
            });
            let s = &self.effective_config.simulation;
            cpass.set_pipeline(if s.compensated_drift || s.magnetic_rotation {
                &self.pipelines.extended_drift
            } else {
                &self.pipelines.verlet_half
            });
            cpass.set_bind_group(0, &self.buffers.bg_verlet, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }

        // 2. Spatial hash + multi-level Blelloch prefix sum + scatter
        self.encode_spatial_hash(encoder, dyn_off);

        // 3. Optional local coordination count (Tersoff) and 3-body Stillinger-Weber
        if plan.need_local {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("local_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.local_count);
            cpass.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }
        self.encode_metal_density(encoder, dyn_off, plan.part_wg);
        if plan.sw_enabled {
            self.encode_sw_three_body(encoder, dyn_off, plan.part_wg);
        }
        self.encode_kspace(encoder, dyn_off, Extent::All(plan.part_wg));

        // 4. Pairwise + external forces + SoftWall + brush + 2nd half-kick
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("forces_and_step"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(if plan.searches {
                // The search uses the forces themselves and has no second half-kick.
                self.pipelines
                    .force_variants
                    .forces_only(&self.pipelines.compute_forces_only)
            } else {
                self.pipelines
                    .force_variants
                    .pipeline(&self.pipelines.compute_forces_and_step)
            });
            cpass.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, plan.a_bytes);
        self.encode_drift_removal(encoder, dyn_off, cur_step.saturating_add(1));

        // 5-7. Stats reduction, thermostat, and chemical reactions
        if stats_schedule.reduce_before_thermostat {
            self.encode_reduce_stats(encoder, dyn_off);
        }
        if plan.need_thermostat {
            self.encode_thermostat_substep(encoder, dyn_off, plan, stats_schedule);
        }
        if reaction_step {
            self.encode_reaction_substep(encoder, plan, dyn_off, with_stats);
        }
    }
}
