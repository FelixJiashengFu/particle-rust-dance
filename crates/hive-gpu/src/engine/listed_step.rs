//! Encodes the passes of [`super::listed`].

use hive_core::dynamics::removes_drift_at;

use crate::compute::stages::listed::{ListPipelines, ModelPipelines};

use super::electrostatics::Extent;
use super::listed::NeighborList;
use super::series::Recorder;
use super::step::{is_final_substep, substep_stats_schedule, StepPlan};
use super::GpuSimulation;

/// Added to the number of a volume move for the step number in its uniforms. Each move and each step
/// then has a number of its own, and the request of one for a new list is not taken for that of
/// another. A run of more than 2^31 steps would only build a few lists too many.
const VOLUME_MOVES: u32 = 1 << 31;

/// Everything that the passes of a list need.
struct Listed<'a> {
    list: &'a NeighborList,
    pipelines: &'a ListPipelines,
    model: &'a ModelPipelines,
    sim: &'a GpuSimulation,
    particle_groups: u32,
}

impl Listed<'_> {
    fn over_particles(&self, pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline) {
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(self.particle_groups, 1, 1);
    }

    fn drift(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        let s = &self.sim.effective_config.simulation;
        pass.set_bind_group(0, &self.list.groups.drift, &[offset]);
        self.over_particles(
            pass,
            if s.compensated_drift || s.magnetic_rotation {
                &self.pipelines.extended_drift
            } else {
                &self.pipelines.drift
            },
        );
    }

    fn follow(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        pass.set_bind_group(0, &self.list.groups.drift, &[offset]);
        self.over_particles(pass, &self.pipelines.follow);
    }

    /// Builds the list if the last drift asked for it, or in any case.
    fn build(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32, always: bool) {
        let groups = &self.list.groups.build[usize::from(always)];
        pass.set_bind_group(0, &groups.sort, &[offset]);
        pass.set_pipeline(&self.pipelines.empty_cells);
        pass.dispatch_workgroups(self.sim.buffers.total_cells.div_ceil(64).max(1), 1, 1);
        self.over_particles(pass, &self.pipelines.count_members);
        // The sums of unchanged counts are unchanged too, so this pass needs no gate.
        let grid = &self.sim.buffers.prefix_sum_dispatch;
        self.sim.pipelines.prefix_sum.dispatch(pass, grid);
        pass.set_bind_group(0, &groups.sort, &[offset]);
        self.over_particles(pass, &self.pipelines.collect_members);
        self.over_particles(pass, &self.pipelines.sort_members);
        pass.set_bind_group(0, &groups.settle, &[offset]);
        self.over_particles(pass, &self.pipelines.settle);
        pass.set_bind_group(0, &groups.rows, &[offset]);
        self.over_particles(pass, &self.model.fill_rows);
    }

    /// Moves the particles by one step of an energy minimization.
    fn search(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        let (work, p) = (&self.list.groups.work, self.pipelines);
        self.add_up(pass, offset, work, [&p.add_work, &p.add_partial_work]);
        self.sim.dispatch_listed_search_step(pass, offset);
        self.follow(pass, offset);
    }

    /// Finds the embedding slopes of a metal and the reciprocal part of an Ewald sum.
    fn seeds(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32, extent: Extent<'_>) {
        if let Some(density) = &self.model.density {
            pass.set_bind_group(0, &self.list.groups.density, &[offset]);
            pass.set_pipeline(density);
            extent.dispatch(pass);
        }
        self.sim.dispatch_kspace(pass, offset, extent, true);
    }

    fn forces(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32, finish_step: bool) {
        self.seeds(pass, offset, Extent::All(self.particle_groups));
        let group = &self.list.groups.forces[usize::from(finish_step)];
        pass.set_bind_group(0, group, &[offset]);
        self.over_particles(pass, &self.model.forces);
    }

    /// Runs the two passes of a sum over all particles.
    fn add_up(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        offset: u32,
        group: &wgpu::BindGroup,
        [particles, partials]: [&wgpu::ComputePipeline; 2],
    ) {
        pass.set_bind_group(0, group, &[offset]);
        pass.set_pipeline(particles);
        pass.dispatch_workgroups(self.sim.particle_count.div_ceil(256).max(1), 1, 1);
        pass.set_pipeline(partials);
        pass.dispatch_workgroups(1, 1, 1);
    }

    fn totals(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        let (totals, p) = (&self.list.groups.totals, self.pipelines);
        self.add_up(pass, offset, totals, [&p.add_particles, &p.add_partials]);
    }

    fn remove_drift(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        let (momentum, p) = (&self.list.groups.momentum, self.pipelines);
        self.add_up(pass, offset, momentum, [&p.add_momenta, &p.add_partials]);
        self.sim.dispatch_listed_drift_removal(pass, offset);
    }

    /// Forces of the new species after reactions. Their cutoffs decide which pairs are listed, so
    /// the rows are written anew. Does nothing if no particle reacted.
    fn products(&self, pass: &mut wgpu::ComputePass<'_>, offset: u32) {
        let groups = &self.list.groups;
        let changed = Extent::Indirect(&self.sim.buffers.reaction_claims);
        let run = |pass: &mut wgpu::ComputePass<'_>, group, pipeline| {
            pass.set_bind_group(0, group, &[offset]);
            pass.set_pipeline(pipeline);
            changed.dispatch(pass);
        };
        run(pass, &groups.drift, &self.pipelines.follow);
        run(pass, &groups.build[1].rows, &self.model.fill_rows);
        // The products have other charges and densities too.
        self.seeds(pass, offset, changed);
        run(pass, &groups.forces[0], &self.model.forces);
    }
}

/// One pass for as many steps as possible. Opening a pass costs more than a small dispatch.
fn open_pass<'a>(
    pass: &'a mut Option<wgpu::ComputePass<'static>>,
    encoder: &mut wgpu::CommandEncoder,
) -> &'a mut wgpu::ComputePass<'static> {
    pass.get_or_insert_with(|| {
        encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("listed_steps"),
                timestamp_writes: None,
            })
            .forget_lifetime()
    })
}

impl GpuSimulation {
    fn listed(&self) -> Option<Listed<'_>> {
        let pipelines = self.list_pipelines.as_ref()?;
        Some(Listed {
            list: self.list.as_ref()?,
            pipelines,
            model: pipelines.model.as_ref()?,
            sim: self,
            particle_groups: self.particle_count.div_ceil(64).max(1),
        })
    }

    /// Builds the list for the particles as they are, with the uniforms in slot zero, and also
    /// evaluates their forces if asked to. The cells are then valid as well. Returns false
    /// without a list.
    pub(super) fn encode_list_refresh(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        with_forces: bool,
    ) -> bool {
        let Some(listed) = self.listed() else {
            return false;
        };
        let mut pass = None;
        listed.build(open_pass(&mut pass, encoder), 0, true);
        if with_forces {
            listed.forces(open_pass(&mut pass, encoder), 0, false);
        }
        drop(pass);
        self.mark_list_fresh();
        true
    }

    fn mark_list_fresh(&mut self) {
        if let Some(list) = &mut self.list {
            list.stale = false;
        }
        self.grid_dirty = false;
        // The particles have moved to other places in memory.
        self.invalidate_visual_cache(false);
    }

    /// Reduces the totals with a list. Returns false without one.
    pub(super) fn encode_list_totals(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        offset: u32,
    ) -> bool {
        let Some(listed) = self.listed() else {
            return false;
        };
        listed.totals(open_pass(&mut None, encoder), offset);
        true
    }

    /// Uniform step number for the passes after a volume move.
    pub(super) fn volume_move_tag(&self) -> u32 {
        VOLUME_MOVES | (self.barostat_counts().attempted as u32 & !VOLUME_MOVES)
    }

    /// Follows the particles into another box, whose uniforms are in slot zero, and evaluates the
    /// forces there. Returns false without a list.
    pub(super) fn encode_list_after_rescaling(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let Some(listed) = self.listed() else {
            return false;
        };
        let mut pass = None;
        let pass = open_pass(&mut pass, encoder);
        listed.follow(pass, 0);
        listed.build(pass, 0, listed.list.stale);
        listed.forces(pass, 0, false);
        true
    }

    /// Encodes `chunk` steps and returns those with a sample.
    pub(super) fn encode_listed_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        chunk: u32,
        until_stats: u32,
        recorder: Option<&dyn Recorder>,
    ) -> Vec<u64> {
        let mut sampled = Vec::new();
        let mut stale = self.list.as_ref().is_some_and(|list| list.stale);
        let mut fresh = false;
        let mut open = None;
        for i in 0..chunk {
            let Some(listed) = self.listed() else {
                break;
            };
            let offset = i * self.buffers.uniform_stride as u32;
            let step = self.step_count + u64::from(i);
            let due = recorder.filter(|recorder| recorder.is_due(step + 1));
            let with_stats =
                is_final_substep(until_stats, chunk, i) || due.is_some_and(|r| r.needs_stats());
            let reacts = plan.can_mutate_species
                && self.effective_config.should_run_reactions_at_step(step + 1);
            let schedule = substep_stats_schedule(
                plan.need_thermostat,
                plan.need_thermostat_stats,
                with_stats && !reacts,
            );
            // Reactions and the pressure tensor use the cells and the storage order.
            fresh = stale || reacts || due.is_some_and(|recorder| recorder.needs_grid());
            stale = false;

            let pass = open_pass(&mut open, encoder);
            if plan.searches {
                listed.search(pass, offset);
            } else {
                listed.drift(pass, offset);
            }
            listed.build(pass, offset, fresh);
            // The search uses the forces themselves and has no second half-kick.
            listed.forces(pass, offset, !plan.searches);
            if removes_drift_at(&self.effective_config, step + 1) {
                listed.remove_drift(pass, offset);
            }
            if schedule.reduce_before_thermostat {
                listed.totals(pass, offset);
            }
            if plan.need_thermostat {
                self.dispatch_thermostat(pass, offset, plan, schedule);
            }
            if schedule.reduce_after_thermostat {
                listed.totals(pass, offset);
            }
            if reacts {
                open = None;
                self.encode_reaction_rounds(encoder, plan, offset);
                let pass = open_pass(&mut open, encoder);
                listed.products(pass, offset);
                if with_stats {
                    listed.totals(pass, offset);
                }
            }
            if let Some(recorder) = due {
                open = None;
                recorder.encode(self, encoder, step, offset);
                sampled.push(step);
            }
        }
        drop(open);
        if let Some(list) = &mut self.list {
            list.stale = stale;
        }
        self.grid_dirty = !fresh;
        self.local_count_fresh = false;
        sampled
    }
}
