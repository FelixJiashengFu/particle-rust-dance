//! Canonical velocity rescaling and removal of the motion of the centre of mass.

use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};
use crate::compute::{create_rw_storage, GpuBuffers};
use crate::types::ExchangeStateGpu;

pub const RESCALE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "rescale",
    shader_name: "velocity_rescale.wgsl",
    shader_label: "velocity_rescale_wgsl",
    bgl_label: "bgl_rescale",
    pl_label: "pl_rescale",
    bg_label: "bg_rescale",
    entry_points: &[
        "choose_factor",
        "apply_factor",
        "sum_momentum",
        "find_drift",
        "find_listed_drift",
        "remove_drift",
    ],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "partial_sums", false),
        BindingSpec::storage(3, "stats_in", true),
        BindingSpec::storage(4, "state", false),
    ],
};

/// Pipelines and the state buffer, built when a run first needs them.
pub(crate) struct RescaleStage {
    layout: wgpu::BindGroupLayout,
    choose_factor: wgpu::ComputePipeline,
    apply_factor: wgpu::ComputePipeline,
    sum_momentum: wgpu::ComputePipeline,
    find_drift: wgpu::ComputePipeline,
    find_listed_drift: wgpu::ComputePipeline,
    remove_drift: wgpu::ComputePipeline,
    pub(crate) state: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Reads the total momentum of a neighbor list instead of the energies.
    listed_group: Option<wgpu::BindGroup>,
}

impl RescaleStage {
    /// `momentum` is where the passes of a neighbor list leave the total momentum.
    pub(crate) fn new(
        device: &wgpu::Device,
        buffers: &GpuBuffers,
        momentum: Option<&wgpu::Buffer>,
    ) -> Self {
        let (module, layout, pipeline_layout) =
            RESCALE_STAGE.create_shader_and_layout(device, crate::shaders::VELOCITY_RESCALE);
        let pipeline =
            |entry| RESCALE_STAGE.make_pipeline(device, entry, &pipeline_layout, &module, entry);
        let size = std::mem::size_of::<ExchangeStateGpu>() as u64;
        let state = create_rw_storage(device, "exchange_state", size, true);
        Self {
            choose_factor: pipeline("choose_factor"),
            apply_factor: pipeline("apply_factor"),
            sum_momentum: pipeline("sum_momentum"),
            find_drift: pipeline("find_drift"),
            find_listed_drift: pipeline("find_listed_drift"),
            remove_drift: pipeline("remove_drift"),
            bind_group: bind(device, &layout, buffers, &buffers.stats_out, &state),
            listed_group: momentum.map(|from| bind(device, &layout, buffers, from, &state)),
            layout,
            state,
        }
    }

    /// Uses the present `buffers`, which grow with the number of particles.
    pub(crate) fn rebind(
        &mut self,
        device: &wgpu::Device,
        buffers: &GpuBuffers,
        momentum: Option<&wgpu::Buffer>,
    ) {
        let (layout, state) = (&self.layout, &self.state);
        self.bind_group = bind(device, layout, buffers, &buffers.stats_out, state);
        self.listed_group = momentum.map(|from| bind(device, layout, buffers, from, state));
    }

    /// Scales the velocities according to the kinetic energy in `stats_out`.
    pub(crate) fn dispatch_rescaling(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        particles: u32,
    ) {
        pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
        pass.set_pipeline(&self.choose_factor);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.apply_factor);
        pass.dispatch_workgroups(particles.div_ceil(64).max(1), 1, 1);
    }

    /// Takes away the drift that follows from the total momentum of a neighbor list.
    pub(crate) fn dispatch_listed_drift_removal(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        particles: u32,
    ) {
        let Some(group) = &self.listed_group else {
            return;
        };
        pass.set_bind_group(0, group, &[dyn_offset]);
        pass.set_pipeline(&self.find_listed_drift);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.remove_drift);
        pass.dispatch_workgroups(particles.div_ceil(64).max(1), 1, 1);
    }

    pub(crate) fn encode_drift_removal(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        particles: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("remove_drift"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
        for (pipeline, groups) in [
            (&self.sum_momentum, particles.div_ceil(256).max(1)),
            (&self.find_drift, 1),
            (&self.remove_drift, particles.div_ceil(64).max(1)),
        ] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &GpuBuffers,
    stats: &wgpu::Buffer,
    state: &wgpu::Buffer,
) -> wgpu::BindGroup {
    RESCALE_STAGE.create_bind_group(
        device,
        layout,
        &[
            buffers.step_uniforms(),
            buffers.particles_a.as_entire_binding(),
            buffers.partial_stats.as_entire_binding(),
            stats.as_entire_binding(),
            state.as_entire_binding(),
        ],
    )
}
