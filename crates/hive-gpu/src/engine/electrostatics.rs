//! Keeps the Ewald sum of the GPU engine in step with its settings, its box and its buffers.

use hive_core::electrostatics::{outgrown_message, EwaldPlan};
use hive_core::{PairInteractionGpu, SpeciesGpu};

use crate::compute::allocate_or_err;
use crate::compute::stages::kspace::{KspaceBuffers, KspacePipelines};

use super::GpuSimulation;

struct Sum {
    plan: EwaldPlan,
    /// The box of the weights on the GPU.
    edges: [f32; 3],
    buffers: KspaceBuffers,
    outgrown: bool,
}

/// Empty without `method: ewald`.
#[derive(Default)]
pub(super) struct Kspace {
    pipelines: Option<KspacePipelines>,
    sum: Option<Sum>,
}

/// Which particles a k-space pass covers.
#[derive(Clone, Copy)]
pub(super) enum Extent<'a> {
    All(u32),
    /// The arguments are zero unless a reaction has changed a species.
    Indirect(&'a wgpu::Buffer),
}

impl Extent<'_> {
    pub(super) fn dispatch(self, pass: &mut wgpu::ComputePass<'_>) {
        match self {
            Self::All(groups) => pass.dispatch_workgroups(groups, 1, 1),
            Self::Indirect(arguments) => pass.dispatch_workgroups_indirect(arguments, 0),
        }
    }
}

impl GpuSimulation {
    fn live_edges(&self) -> [f32; 3] {
        let s = &self.effective_config.simulation;
        s.size.as_array(s.three_dimensions)
    }

    /// A new run chooses its wave vectors from its own box.
    pub(super) fn forget_wave_vectors(&mut self) {
        self.kspace.sum = None;
    }

    /// The wave vectors in use, or `None` without an Ewald sum.
    pub fn ewald_plan(&self) -> Option<&EwaldPlan> {
        self.kspace.sum.as_ref().map(|sum| &sum.plan)
    }

    /// Prepares the Ewald sum for the current settings and buffers. Returns the tables with the
    /// energies of the single charges and with the `α` of the sum, or `None` without the block.
    pub(super) fn prepare_electrostatics(
        &mut self,
        species: &[SpeciesGpu],
        pair_table: &[PairInteractionGpu],
    ) -> Option<(Vec<SpeciesGpu>, Vec<PairInteractionGpu>)> {
        if self.effective_config.electrostatics.is_none() {
            self.kspace.sum = None;
            return None;
        }
        if let Err(err) = self.prepare_wave_vectors() {
            self.health
                .record(&err.context("the Ewald sum could not be prepared"));
        }
        let plan = self.ewald_plan();
        let (mut species, mut pair_table) = (species.to_vec(), pair_table.to_vec());
        if let Some(plan) = plan {
            plan.adopt(&mut pair_table);
        }
        let energies = self.effective_config.electrostatic_self_energies();
        for (species, energy) in species.iter_mut().zip(energies) {
            species.set_electrostatic_self_energy(energy as f32);
        }
        Some((species, pair_table))
    }

    fn prepare_wave_vectors(&mut self) -> anyhow::Result<()> {
        let edges = self.live_edges();
        let previous = self.kspace.sum.take();
        // The vectors outlive volume moves, but not a change of the settings or of the box by the
        // user.
        let kept = previous.filter(|s| s.edges == edges && s.plan.matches(&self.effective_config));
        let (plan, outgrown) = match kept {
            Some(sum) => (Some(sum.plan), sum.outgrown),
            None => (EwaldPlan::for_config(&self.effective_config)?, false),
        };
        let Some(plan) = plan else {
            return Ok(());
        };
        let device = &self.device;
        let pipelines = self
            .kspace
            .pipelines
            .get_or_insert_with(|| KspacePipelines::new(device));
        let buffers = allocate_or_err(device, || {
            let seeds = self.list.as_ref().map(|list| list.seeds());
            KspaceBuffers::new(device, pipelines, &self.buffers, seeds, &plan)
        })?;
        buffers.write(&self.queue, &plan, &plan.table(edges));
        self.kspace.sum = Some(Sum {
            plan,
            edges,
            buffers,
            outgrown,
        });
        Ok(())
    }

    /// After a change of the live box: the same wave vectors get the weights of the new one.
    pub(super) fn rescale_wave_vectors(&mut self) {
        let edges = self.live_edges();
        let Some(sum) = self.kspace.sum.as_mut().filter(|sum| sum.edges != edges) else {
            return;
        };
        sum.edges = edges;
        sum.buffers
            .write(&self.queue, &sum.plan, &sum.plan.table(edges));
        if !sum.outgrown && sum.plan.outgrown(edges) {
            sum.outgrown = true;
            log::warn!("{}", outgrown_message(&sum.plan, edges));
        }
    }

    /// Leaves the reciprocal part where the force pass continues from it: in `particles_a`, or
    /// with a neighbor list in its seeds.
    pub(super) fn encode_kspace(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        extent: Extent<'_>,
    ) {
        self.encode_kspace_passes(encoder, dyn_offset, extent, true);
    }

    /// The same as a part of `pass`.
    pub(super) fn dispatch_kspace(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        extent: Extent<'_>,
        forces: bool,
    ) {
        let (Some(sum), Some(pipelines)) = (&self.kspace.sum, &self.kspace.pipelines) else {
            return;
        };
        let dispatch = |pass: &mut wgpu::ComputePass<'_>| extent.dispatch(pass);
        sum.buffers
            .encode_structure(pass, pipelines, dyn_offset, dispatch);
        if forces {
            sum.buffers.encode_forces(pass, dyn_offset, dispatch);
        }
    }

    /// Structure factors alone, for a pressure tensor between two steps.
    pub(super) fn encode_structure_factors(&self, encoder: &mut wgpu::CommandEncoder) {
        let groups = self.particle_count.div_ceil(64).max(1);
        self.encode_kspace_passes(encoder, 0, Extent::All(groups), false);
    }

    fn encode_kspace_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        extent: Extent<'_>,
        forces: bool,
    ) {
        if self.kspace.sum.is_none() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kspace"),
            timestamp_writes: None,
        });
        self.dispatch_kspace(&mut pass, dyn_offset, extent, forces);
    }

    /// The pass that completes the pressure tensors in `series`.
    pub(super) fn kspace_stress_pass(
        &self,
        series: &wgpu::Buffer,
    ) -> Option<(wgpu::ComputePipeline, wgpu::BindGroup)> {
        let sum = self.kspace.sum.as_ref()?;
        let pipelines = self.kspace.pipelines.as_ref()?;
        let pass = sum
            .buffers
            .stress_pass(&self.device, pipelines, &self.buffers, series);
        Some(pass)
    }
}
