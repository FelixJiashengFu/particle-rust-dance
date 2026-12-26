use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const VERLET_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "verlet",
    shader_name: "verlet_half.wgsl",
    shader_label: "verlet_half_wgsl",
    bgl_label: "bgl_verlet",
    pl_label: "pl_verlet",
    bg_label: "bg_verlet",
    entry_points: &["verlet_half", "apply_clusters", "barostat_rescale"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "aux", false),
        BindingSpec::storage(3, "cluster_by_orig", true),
        BindingSpec::storage(4, "species", true),
    ],
};

pub(crate) struct IntegrationStage {
    pub bgl: wgpu::BindGroupLayout,
    pub verlet_half: wgpu::ComputePipeline,
    pub extended_drift: wgpu::ComputePipeline,
    pub apply_clusters: wgpu::ComputePipeline,
    pub barostat_rescale: wgpu::ComputePipeline,
}

pub(crate) fn build_integration_stage(device: &wgpu::Device) -> IntegrationStage {
    let (module, bgl, pl) =
        VERLET_STAGE.create_shader_and_layout(device, crate::shaders::VERLET_HALF);
    IntegrationStage {
        bgl,
        verlet_half: VERLET_STAGE.make_pipeline(device, "verlet_half", &pl, &module, "verlet_half"),
        extended_drift: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("extended_drift"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("verlet_half"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("EXTENDED_DRIFT", 1.0)],
                ..Default::default()
            },
            cache: None,
        }),
        barostat_rescale: VERLET_STAGE.make_pipeline(
            device,
            "barostat_rescale",
            &pl,
            &module,
            "barostat_rescale",
        ),
        apply_clusters: VERLET_STAGE.make_pipeline(
            device,
            "apply_clusters",
            &pl,
            &module,
            "apply_clusters",
        ),
    }
}

pub(crate) struct VerletBgBuffers<'a> {
    pub particles_a: &'a wgpu::Buffer,
    pub aux_a: &'a wgpu::Buffer,
    pub cluster_upload: &'a wgpu::Buffer,
    pub species: &'a wgpu::Buffer,
}

pub(crate) fn create_verlet_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    buffers: VerletBgBuffers<'_>,
) -> wgpu::BindGroup {
    VERLET_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            buffers.particles_a.as_entire_binding(),
            buffers.aux_a.as_entire_binding(),
            buffers.cluster_upload.as_entire_binding(),
            buffers.species.as_entire_binding(),
        ],
    )
}
