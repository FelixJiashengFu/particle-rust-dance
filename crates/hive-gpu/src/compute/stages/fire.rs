//! Energy minimization with FIRE 2.0, see [`hive_core::fire`].

use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};
use crate::compute::{create_rw_storage, GpuBuffers};
use crate::types::FireStateGpu;

pub const FIRE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "fire",
    shader_name: "fire.wgsl",
    shader_label: "fire_wgsl",
    bgl_label: "bgl_fire",
    pl_label: "pl_fire",
    bg_label: "bg_fire",
    entry_points: &["sum_work", "plan_step", "plan_listed_step", "take_step"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "aux", false),
        BindingSpec::storage(3, "partial_sums", false),
        BindingSpec::storage(4, "state", false),
    ],
};

/// Pipelines and the state buffer, built when a run first needs them.
pub(crate) struct FireStage {
    layout: wgpu::BindGroupLayout,
    sum_work: wgpu::ComputePipeline,
    plan_step: wgpu::ComputePipeline,
    plan_listed_step: wgpu::ComputePipeline,
    take_step: wgpu::ComputePipeline,
    pub(crate) state: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl FireStage {
    pub(crate) fn new(device: &wgpu::Device, buffers: &GpuBuffers) -> Self {
        let (module, layout, pipeline_layout) =
            FIRE_STAGE.create_shader_and_layout(device, crate::shaders::FIRE);
        let pipeline =
            |entry| FIRE_STAGE.make_pipeline(device, entry, &pipeline_layout, &module, entry);
        let size = std::mem::size_of::<FireStateGpu>() as u64;
        let state = create_rw_storage(device, "fire_state", size, true);
        Self {
            sum_work: pipeline("sum_work"),
            plan_step: pipeline("plan_step"),
            plan_listed_step: pipeline("plan_listed_step"),
            take_step: pipeline("take_step"),
            bind_group: bind(device, &layout, buffers, &state),
            layout,
            state,
        }
    }

    /// Uses the present `buffers`, which grow with the number of particles.
    pub(crate) fn rebind(&mut self, device: &wgpu::Device, buffers: &GpuBuffers) {
        self.bind_group = bind(device, &self.layout, buffers, &self.state);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        passes: &[(&wgpu::ComputePipeline, u32)],
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fire"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
        for (pipeline, groups) in passes {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(*groups, 1, 1);
        }
    }

    /// Moves the particles by one step of the search.
    pub(crate) fn encode_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        particles: u32,
    ) {
        let passes = [
            (&self.sum_work, particles.div_ceil(256).max(1)),
            (&self.plan_step, 1),
            (&self.take_step, particles.div_ceil(64).max(1)),
        ];
        self.encode(encoder, dyn_offset, &passes);
    }

    /// The same with sums that the passes of a neighbor list have left in `partial_stats`.
    pub(crate) fn dispatch_listed_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        particles: u32,
    ) {
        pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
        pass.set_pipeline(&self.plan_listed_step);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.take_step);
        pass.dispatch_workgroups(particles.div_ceil(64).max(1), 1, 1);
    }

    /// Brings all particles to rest where they are, if the state holds no planned move.
    pub(crate) fn encode_stop(&self, encoder: &mut wgpu::CommandEncoder, particles: u32) {
        let stop = [(&self.take_step, particles.div_ceil(64).max(1))];
        self.encode(encoder, 0, &stop);
    }
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &GpuBuffers,
    state: &wgpu::Buffer,
) -> wgpu::BindGroup {
    FIRE_STAGE.create_bind_group(
        device,
        layout,
        &[
            buffers.step_uniforms(),
            buffers.particles_a.as_entire_binding(),
            buffers.aux_a.as_entire_binding(),
            buffers.partial_stats.as_entire_binding(),
            state.as_entire_binding(),
        ],
    )
}
