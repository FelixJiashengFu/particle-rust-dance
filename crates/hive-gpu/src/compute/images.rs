//! Keep the same bind group layouts on reload, specializing only the
//! pipelines which calculate periodic displacements or electrostatics.
use super::*;
use crate::shaders;

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct PairPrecision {
    pub images: bool,
    pub coordination: bool,
    /// Charged pairs interact.
    pub charges: bool,
    /// The force pass continues from the reciprocal part of an Ewald sum.
    pub reciprocal: bool,
    /// Compiles the Sutton-Chen potential into the pair shaders.
    pub metals: bool,
}

use hive_core::gpu_flags::{
    PAIR_PRECISION_CHARGES, PAIR_PRECISION_COORDINATION, PAIR_PRECISION_IMAGES,
    PAIR_PRECISION_METALS, PAIR_PRECISION_RECIPROCAL,
};

impl PairPrecision {
    pub(crate) fn constant(self) -> (&'static str, f64) {
        let mut bits = 0u32;
        if self.images {
            bits |= PAIR_PRECISION_IMAGES;
        }
        if self.coordination {
            bits |= PAIR_PRECISION_COORDINATION;
        }
        if self.charges {
            bits |= PAIR_PRECISION_CHARGES;
        }
        if self.reciprocal {
            bits |= PAIR_PRECISION_RECIPROCAL;
        }
        if self.metals {
            bits |= PAIR_PRECISION_METALS;
        }
        ("PAIR_PRECISION", f64::from(bits))
    }
}

impl ComputeStageDescriptor {
    pub(crate) fn image_pipeline(
        &self,
        device: &wgpu::Device,
        entry: &str,
        bgl: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        precision: PairPrecision,
    ) -> wgpu::ComputePipeline {
        let layout = self.create_pipeline_layout(device, bgl);
        if precision == PairPrecision::default() {
            return self.make_pipeline(device, entry, &layout, module, entry);
        }
        debug_assert!(self.entry_points.contains(&entry));
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[precision.constant()],
                ..Default::default()
            },
            cache: None,
        })
    }
}

impl ComputePipelines {
    /// Selecting a different precision also invalidates any cached stress
    /// pipeline. Numeric parameter changes never require recompiling.
    pub(crate) fn set_image_mode(&mut self, device: &wgpu::Device, enabled: PairPrecision) -> bool {
        if enabled == self.pair_precision {
            return false;
        }
        let module = |stage: &ComputeStageDescriptor, code: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(stage.shader_label),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
        };
        let forces = module(&FORCES_STAGE, shaders::FORCES_AND_STEP);
        let sw = module(&SW_BUILD_STAGE, shaders::SW_THREE_BODY);
        self.compute_forces_only = FORCES_STAGE.image_pipeline(
            device,
            "compute_forces_only",
            &self.bgl_forces,
            &forces,
            enabled,
        );
        self.compute_forces_and_step = FORCES_STAGE.image_pipeline(
            device,
            "compute_forces_and_step",
            &self.bgl_forces,
            &forces,
            enabled,
        );
        let neighbors = module(&LOCAL_COUNT_STAGE, shaders::LOCAL_COUNT);
        self.local_count = LOCAL_COUNT_STAGE.image_pipeline(
            device,
            "compute_local_count",
            &self.bgl_local_count,
            &neighbors,
            enabled,
        );
        // Other models never pay for this pipeline.
        self.metal_density = enabled.metals.then(|| {
            LOCAL_COUNT_STAGE.image_pipeline(
                device,
                "compute_metal_density",
                &self.bgl_local_count,
                &neighbors,
                enabled,
            )
        });
        self.sw_build_neighbors = SW_BUILD_STAGE.image_pipeline(
            device,
            "sw_build_neighbors",
            &self.bgl_sw_build,
            &sw,
            enabled,
        );
        self.sw_eval_three_body = SW_EVAL_STAGE.image_pipeline(
            device,
            "sw_eval_three_body",
            &self.bgl_sw_eval,
            &sw,
            enabled,
        );
        self.propose_reactions = REACTIONS_STAGE.image_pipeline(
            device,
            "propose_reactions",
            &self.bgl_reactions,
            &module(&REACTIONS_STAGE, shaders::REACTIONS),
            enabled,
        );
        self.pair_precision = enabled;
        true
    }
}
