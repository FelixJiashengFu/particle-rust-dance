//! Reciprocal part of the Ewald sum. Most runs never need it, so it is built on first use.

use std::num::NonZeroU64;

use hive_core::electrostatics::{EwaldPlan, WaveTable};
use hive_core::SimUniformsGpu;

use crate::compute::buffers::{create_rw_storage, GpuBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};
use crate::limits::GpuLimitsValidator;
use crate::types::WaveGroupGpu;

const UNIFORMS: BindingSpec = BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE);
const SITES: BindingSpec = BindingSpec::storage(3, "sites", false);
const WAVES: BindingSpec = BindingSpec::storage(4, "waves", true);
const STRUCTURE: BindingSpec = BindingSpec::storage(5, "structure", false);

pub const KSPACE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "kspace",
    shader_name: "kspace.wgsl",
    shader_label: "kspace_wgsl",
    bgl_label: "bgl_kspace",
    pl_label: "pl_kspace",
    bg_label: "bg_kspace",
    entry_points: &["kspace_sites", "kspace_structure", "kspace_exact_structure"],
    bindings: &[
        UNIFORMS,
        BindingSpec::storage(1, "particles_in", true),
        BindingSpec::storage(2, "species", true),
        SITES,
        WAVES,
        STRUCTURE,
    ],
};

/// Leaves the reciprocal part in the particles, for the force pass over the cells.
pub const KSPACE_FORCES_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "kspace_forces",
    shader_name: "kspace.wgsl",
    shader_label: "kspace_wgsl",
    bgl_label: "bgl_kspace_forces",
    pl_label: "pl_kspace_forces",
    bg_label: "bg_kspace_forces",
    entry_points: &["kspace_forces"],
    bindings: &[
        UNIFORMS,
        SITES,
        WAVES,
        STRUCTURE,
        BindingSpec::storage(6, "particles_out", false),
    ],
};

/// Leaves it in buffers of the neighbor list, whose particles stay in place.
pub const KSPACE_SEEDS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "kspace_seeds",
    shader_name: "kspace.wgsl",
    shader_label: "kspace_wgsl",
    bgl_label: "bgl_kspace_seeds",
    pl_label: "pl_kspace_seeds",
    bg_label: "bg_kspace_seeds",
    entry_points: &["kspace_seeds"],
    bindings: &[
        UNIFORMS,
        SITES,
        WAVES,
        STRUCTURE,
        BindingSpec::storage(8, "seeds", false),
        BindingSpec::storage(9, "virial_out", false),
    ],
};

pub const KSPACE_STRESS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "kspace_stress",
    shader_name: "kspace.wgsl",
    shader_label: "kspace_wgsl",
    bgl_label: "bgl_kspace_stress",
    pl_label: "pl_kspace_stress",
    bg_label: "bg_kspace_stress",
    entry_points: &["kspace_stress"],
    bindings: &[
        UNIFORMS,
        WAVES,
        STRUCTURE,
        BindingSpec::storage(7, "series", false),
    ],
};

/// Bytes of one `ChargeSite` and of one `Structure`.
const SITE_BYTES: usize = 48;
const STRUCTURE_BYTES: usize = 80;

pub(crate) struct KspacePipelines {
    layout: wgpu::BindGroupLayout,
    sites: wgpu::ComputePipeline,
    structure: wgpu::ComputePipeline,
    exact_structure: wgpu::ComputePipeline,
    forces: Pass,
    seeds: Pass,
    stress: Pass,
}

/// A pipeline with the layout of its bind group.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl KspacePipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let (module, layout, pipeline_layout) =
            KSPACE_STAGE.create_shader_and_layout(device, crate::shaders::KSPACE);
        let pipeline = |stage: &ComputeStageDescriptor, layout: &_, entry| {
            stage.make_pipeline(device, entry, layout, &module, entry)
        };
        // Each of these stages has one entry point, which has the name of the stage.
        let pass = |stage: &ComputeStageDescriptor| {
            let layout = stage.create_bind_group_layout(device);
            let pipeline_layout = stage.create_pipeline_layout(device, &layout);
            Pass {
                pipeline: pipeline(stage, &pipeline_layout, stage.name),
                layout,
            }
        };
        Self {
            sites: pipeline(&KSPACE_STAGE, &pipeline_layout, "kspace_sites"),
            structure: pipeline(&KSPACE_STAGE, &pipeline_layout, "kspace_structure"),
            exact_structure: pipeline(&KSPACE_STAGE, &pipeline_layout, "kspace_exact_structure"),
            forces: pass(&KSPACE_FORCES_STAGE),
            seeds: pass(&KSPACE_SEEDS_STAGE),
            stress: pass(&KSPACE_STRESS_STAGE),
            layout,
        }
    }
}

/// Wave vectors that share one evaluation of sine and cosine in the shader.
const GROUP: usize = 8;

/// The weights of `table` in the layout of the shader. Rows that do not fill their last group are
/// padded with members of weight zero.
fn pack(plan: &EwaldPlan, table: &WaveTable) -> Vec<WaveGroupGpu> {
    let [outer, second, inner] = plan.axes();
    let mut groups = Vec::with_capacity(group_count(plan));
    for row in plan.rows() {
        for offset in (0..row.len).step_by(GROUP) {
            let mut group = WaveGroupGpu::default();
            group.n[outer] = row.outer[0];
            group.n[second] = row.outer[1];
            group.n[inner] = row.first + offset as i32 - 1;
            let members = row.start + offset..row.start + row.len.min(offset + GROUP);
            for (i, wave) in members.enumerate() {
                group.energy[i] = table.energy[wave] as f32;
                group.virial[i] = table.virial[wave] as f32;
            }
            groups.push(group);
        }
    }
    // The shortest vectors along both outer directions are always present, so that there are at
    // least two rows.
    for (group, own) in groups.iter_mut().zip([table.own_energy, table.own_virial]) {
        group.n[3] = (own as f32).to_bits() as i32;
    }
    groups
}

fn group_count(plan: &EwaldPlan) -> usize {
    let rows = plan.rows().iter();
    rows.map(|row| row.len.div_ceil(GROUP)).sum()
}

/// Buffers for one set of wave vectors, bound to the particle buffers that are live now.
pub(crate) struct KspaceBuffers {
    waves: wgpu::Buffer,
    structure: wgpu::Buffer,
    group: wgpu::BindGroup,
    /// Whether the structure factors must not depend on the order of the particles.
    exact: bool,
    /// The pass that hands the result over to the force pass in use.
    handover: (wgpu::ComputePipeline, wgpu::BindGroup),
    /// Workgroups of the structure factor pass, one for every group of wave vectors.
    wave_groups: u32,
}

fn ring_slot(buffers: &GpuBuffers) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: &buffers.uniform_ring,
        offset: 0,
        size: NonZeroU64::new(std::mem::size_of::<SimUniformsGpu>() as u64),
    })
}

impl KspaceBuffers {
    /// `seeds` belongs to the neighbor list, if there is one. The particles are then those in
    /// `particles_a`, otherwise the sorted ones in `particles_b`.
    pub(crate) fn new(
        device: &wgpu::Device,
        pipelines: &KspacePipelines,
        buffers: &GpuBuffers,
        seeds: Option<&wgpu::Buffer>,
        plan: &EwaldPlan,
    ) -> anyhow::Result<Self> {
        let limits = GpuLimitsValidator::from_device(device);
        let storage = |label, count, stride| -> anyhow::Result<wgpu::Buffer> {
            let bytes = limits.validate_storage_buffer_bytes(label, count, stride)?;
            Ok(create_rw_storage(device, label, bytes, false))
        };
        // The shader takes the number of groups from the length of this buffer.
        let groups = group_count(plan);
        let group_bytes = std::mem::size_of::<WaveGroupGpu>();
        let waves = storage("kspace_waves", groups, group_bytes)?;
        let sites = storage("kspace_sites", buffers.particle_cap, SITE_BYTES)?;
        let structure = storage("kspace_structure", groups, STRUCTURE_BYTES)?;
        let group = KSPACE_STAGE.create_bind_group(
            device,
            &pipelines.layout,
            &[
                ring_slot(buffers),
                match seeds {
                    Some(_) => buffers.particles_a.as_entire_binding(),
                    None => buffers.particles_b.as_entire_binding(),
                },
                buffers.species.as_entire_binding(),
                sites.as_entire_binding(),
                waves.as_entire_binding(),
                structure.as_entire_binding(),
            ],
        );
        let (stage, pass, targets) = match seeds {
            Some(seeds) => (
                &KSPACE_SEEDS_STAGE,
                &pipelines.seeds,
                vec![seeds, &buffers.virial],
            ),
            None => (
                &KSPACE_FORCES_STAGE,
                &pipelines.forces,
                vec![&buffers.particles_a],
            ),
        };
        let resources: Vec<_> = std::iter::once(ring_slot(buffers))
            .chain(
                [&sites, &waves, &structure]
                    .into_iter()
                    .chain(targets)
                    .map(|buffer| buffer.as_entire_binding()),
            )
            .collect();
        let handover = (
            pass.pipeline.clone(),
            stage.create_bind_group(device, &pass.layout, &resources),
        );
        Ok(Self {
            waves,
            structure,
            group,
            exact: seeds.is_some(),
            handover,
            wave_groups: limits.validate_dispatch_1d("kspace_structure", groups as u32, 1)?,
        })
    }

    /// Writes the weights for another box. The number of vectors is that of [`Self::new`].
    pub(crate) fn write(&self, queue: &wgpu::Queue, plan: &EwaldPlan, table: &WaveTable) {
        queue.write_buffer(&self.waves, 0, bytemuck::cast_slice(&pack(plan, table)));
    }

    /// Structure factors of the present particles.
    pub(crate) fn encode_structure(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: &KspacePipelines,
        dyn_offset: u32,
        dispatch: impl Fn(&mut wgpu::ComputePass<'_>),
    ) {
        pass.set_bind_group(0, &self.group, &[dyn_offset]);
        pass.set_pipeline(&pipelines.sites);
        dispatch(pass);
        pass.set_pipeline(if self.exact {
            &pipelines.exact_structure
        } else {
            &pipelines.structure
        });
        pass.dispatch_workgroups(self.wave_groups, 1, 1);
    }

    /// Seeds the force pass, after [`Self::encode_structure`] in the same pass. `dispatch` runs
    /// over all particles.
    pub(crate) fn encode_forces(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_offset: u32,
        dispatch: impl Fn(&mut wgpu::ComputePass<'_>),
    ) {
        let (pipeline, group) = &self.handover;
        pass.set_bind_group(0, group, &[dyn_offset]);
        pass.set_pipeline(pipeline);
        dispatch(pass);
    }

    /// The pass that adds the reciprocal part to the tensors in `series`.
    pub(crate) fn stress_pass(
        &self,
        device: &wgpu::Device,
        pipelines: &KspacePipelines,
        buffers: &GpuBuffers,
        series: &wgpu::Buffer,
    ) -> (wgpu::ComputePipeline, wgpu::BindGroup) {
        let group = KSPACE_STRESS_STAGE.create_bind_group(
            device,
            &pipelines.stress.layout,
            &[
                ring_slot(buffers),
                self.waves.as_entire_binding(),
                self.structure.as_entire_binding(),
                series.as_entire_binding(),
            ],
        );
        (pipelines.stress.pipeline.clone(), group)
    }
}
