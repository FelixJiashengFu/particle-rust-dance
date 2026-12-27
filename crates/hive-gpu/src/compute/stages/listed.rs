//! Compute stages of the stored neighbor list, see `engine/listed.rs`.

use hive_core::PairInteractionGpu;

use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};
use crate::compute::PairPrecision;

use super::forces::pair_constants;

const UNIFORMS: BindingSpec = BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE);

pub const LIST_DRIFT_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_drift",
    shader_name: "list_drift.wgsl",
    shader_label: "list_drift_wgsl",
    bgl_label: "bgl_list_drift",
    pl_label: "pl_list_drift",
    bg_label: "bg_list_drift",
    entry_points: &["listed_drift", "follow"],
    bindings: &[
        UNIFORMS,
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "aux", false),
        BindingSpec::storage(3, "species", true),
        BindingSpec::uniform(4, "params", false, None),
        BindingSpec::uniform(5, "built", false, None),
        BindingSpec::storage(6, "sites", false),
        BindingSpec::storage(7, "anchors", true),
        BindingSpec::storage(8, "wanted", false),
    ],
};

pub const LIST_SORT_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_sort",
    shader_name: "list_sort.wgsl",
    shader_label: "list_sort_wgsl",
    bgl_label: "bgl_list_sort",
    pl_label: "pl_list_sort",
    bg_label: "bg_list_sort",
    entry_points: &[
        "empty_cells",
        "count_members",
        "collect_members",
        "sort_members",
    ],
    bindings: &[
        UNIFORMS,
        BindingSpec::uniform(1, "gate", false, None),
        BindingSpec::storage(2, "particles_src", true),
        BindingSpec::storage(3, "aux_src", true),
        BindingSpec::storage(4, "cell_counts", false),
        BindingSpec::storage(5, "cell_offsets", true),
        BindingSpec::storage(6, "cell_cursor", false),
        BindingSpec::storage(7, "cell_items", false),
        BindingSpec::storage(8, "particles_dst", false),
        BindingSpec::storage(9, "aux_dst", false),
    ],
};

pub const LIST_SETTLE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_settle",
    shader_name: "list_rows.wgsl",
    shader_label: "list_rows_wgsl",
    bgl_label: "bgl_list_settle",
    pl_label: "pl_list_settle",
    bg_label: "bg_list_settle",
    entry_points: &["settle"],
    bindings: &[
        UNIFORMS,
        BindingSpec::uniform(1, "gate", false, None),
        BindingSpec::storage(3, "list_state", false),
        BindingSpec::storage(4, "sites", false),
        BindingSpec::storage(5, "sorted", true),
        BindingSpec::storage(6, "sorted_aux", true),
        BindingSpec::storage(7, "particles", false),
        BindingSpec::storage(8, "aux", false),
        BindingSpec::storage(9, "anchors", false),
    ],
};

pub const LIST_ROWS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_rows",
    shader_name: "list_rows.wgsl",
    shader_label: "list_rows_wgsl",
    bgl_label: "bgl_list_rows",
    pl_label: "pl_list_rows",
    bg_label: "bg_list_rows",
    entry_points: &["fill_rows"],
    bindings: &[
        UNIFORMS,
        BindingSpec::uniform(1, "gate", false, None),
        BindingSpec::uniform(2, "params", false, None),
        BindingSpec::storage(3, "list_state", false),
        BindingSpec::storage(4, "sites", false),
        BindingSpec::storage(10, "cell_offsets", true),
        BindingSpec::storage(11, "reach_sq", true),
        BindingSpec::storage(12, "rows", false),
    ],
};

pub const LIST_FORCES_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_forces",
    shader_name: "list_forces.wgsl",
    shader_label: "list_forces_wgsl",
    bgl_label: "bgl_list_forces",
    pl_label: "pl_list_forces",
    bg_label: "bg_list_forces",
    entry_points: &["listed_forces"],
    bindings: &[
        UNIFORMS,
        BindingSpec::uniform(1, "params", false, None),
        BindingSpec::uniform(2, "built", false, None),
        BindingSpec::uniform(3, "mode", false, None),
        BindingSpec::storage(4, "particles", false),
        BindingSpec::storage(5, "virial_out", false),
        BindingSpec::storage(6, "sites", true),
        BindingSpec::storage(7, "rows", true),
        BindingSpec::storage(8, "cell_offsets", true),
        BindingSpec::storage(9, "species", true),
        BindingSpec::storage(10, "pair_table", true),
        BindingSpec::storage(11, "seeds", true),
    ],
};

/// Embedding slopes of a metal, which the force pass needs of both partners.
pub const LIST_DENSITY_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_density",
    shader_name: "list_density.wgsl",
    shader_label: "list_density_wgsl",
    bgl_label: "bgl_list_density",
    pl_label: "pl_list_density",
    bg_label: "bg_list_density",
    entry_points: &["listed_density"],
    bindings: &[
        UNIFORMS,
        BindingSpec::uniform(1, "params", false, None),
        BindingSpec::uniform(2, "built", false, None),
        BindingSpec::storage(3, "sites", true),
        BindingSpec::storage(4, "rows", true),
        BindingSpec::storage(5, "cell_offsets", true),
        BindingSpec::storage(6, "pair_table", true),
        BindingSpec::storage(7, "seeds", false),
    ],
};

pub const LIST_TOTALS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_totals",
    shader_name: "list_totals.wgsl",
    shader_label: "list_totals_wgsl",
    bgl_label: "bgl_list_totals",
    pl_label: "pl_list_totals",
    bg_label: "bg_list_totals",
    entry_points: &["add_particles", "add_momenta", "add_partials"],
    bindings: &[
        UNIFORMS,
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "virial_in", true),
        BindingSpec::storage(3, "partial_totals", false),
        BindingSpec::storage(4, "totals_out", false),
    ],
};

/// Sums of an energy minimization. They need more digits than the totals of a trajectory.
pub const LIST_FIRE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "list_fire",
    shader_name: "list_fire.wgsl",
    shader_label: "list_fire_wgsl",
    bgl_label: "bgl_list_fire",
    pl_label: "pl_list_fire",
    bg_label: "bg_list_fire",
    entry_points: &["add_work", "add_partial_work"],
    bindings: &[
        UNIFORMS,
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "partial_work", false),
        BindingSpec::storage(3, "work_out", false),
    ],
};

/// One stage with its layouts, ready to make pipelines and bind groups.
pub(crate) struct Stage {
    descriptor: &'static ComputeStageDescriptor,
    module: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
}

impl Stage {
    fn new(
        device: &wgpu::Device,
        descriptor: &'static ComputeStageDescriptor,
        source: &str,
    ) -> Self {
        let (module, bind_group_layout, pipeline_layout) =
            descriptor.create_shader_and_layout(device, source);
        Self {
            descriptor,
            module,
            bind_group_layout,
            pipeline_layout,
        }
    }

    fn pipeline(&self, device: &wgpu::Device, entry: &'static str) -> wgpu::ComputePipeline {
        self.specialized(device, entry, &[])
    }

    fn specialized(
        &self,
        device: &wgpu::Device,
        entry: &'static str,
        constants: &[(&str, f64)],
    ) -> wgpu::ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&self.pipeline_layout),
            module: &self.module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        })
    }

    pub(crate) fn bind(
        &self,
        device: &wgpu::Device,
        resources: &[wgpu::BindingResource<'_>],
    ) -> wgpu::BindGroup {
        self.descriptor
            .create_bind_group(device, &self.bind_group_layout, resources)
    }
}

/// Pipelines of the neighbor list. They are built when a configuration first asks for a list.
pub(crate) struct ListPipelines {
    pub(crate) drift_stage: Stage,
    pub(crate) sort_stage: Stage,
    pub(crate) settle_stage: Stage,
    pub(crate) rows_stage: Stage,
    pub(crate) forces_stage: Stage,
    pub(crate) density_stage: Stage,
    pub(crate) totals_stage: Stage,
    pub(crate) fire_stage: Stage,

    pub(crate) drift: wgpu::ComputePipeline,
    pub(crate) extended_drift: wgpu::ComputePipeline,
    pub(crate) follow: wgpu::ComputePipeline,
    pub(crate) empty_cells: wgpu::ComputePipeline,
    pub(crate) count_members: wgpu::ComputePipeline,
    pub(crate) collect_members: wgpu::ComputePipeline,
    pub(crate) sort_members: wgpu::ComputePipeline,
    pub(crate) settle: wgpu::ComputePipeline,
    pub(crate) add_particles: wgpu::ComputePipeline,
    pub(crate) add_momenta: wgpu::ComputePipeline,
    pub(crate) add_partials: wgpu::ComputePipeline,
    pub(crate) add_work: wgpu::ComputePipeline,
    pub(crate) add_partial_work: wgpu::ComputePipeline,
    /// Present once [`Self::select`] has seen the potentials.
    pub(crate) model: Option<ModelPipelines>,
}

/// Pipelines that are specialized for the potentials in use.
pub(crate) struct ModelPipelines {
    pub(crate) fill_rows: wgpu::ComputePipeline,
    /// Present while the model has metals.
    pub(crate) density: Option<wgpu::ComputePipeline>,
    /// All forces come from this one pipeline, during a step and between steps. Two pipelines
    /// could round the same force differently.
    pub(crate) forces: wgpu::ComputePipeline,
    constants: ListConstants,
}

/// Pipeline constants that follow from the pair table.
#[derive(Clone, Debug, PartialEq)]
struct ListConstants {
    species: (&'static str, f64),
    forces: Vec<(&'static str, f64)>,
    precision: PairPrecision,
}

impl ListConstants {
    fn new(
        pair_table: &[PairInteractionGpu],
        precision: PairPrecision,
        fine_scalars: bool,
    ) -> Self {
        let species = ("ONE_SPECIES", f64::from(u8::from(pair_table.len() == 1)));
        let mut forces = pair_constants(pair_table, precision);
        forces.push(species);
        forces.push(("FINE_SCALARS", f64::from(u8::from(fine_scalars))));
        Self {
            species,
            forces,
            precision,
        }
    }
}

impl ListPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let drift = Stage::new(device, &LIST_DRIFT_STAGE, crate::shaders::LIST_DRIFT);
        let sort = Stage::new(device, &LIST_SORT_STAGE, crate::shaders::LIST_SORT);
        let settle = Stage::new(device, &LIST_SETTLE_STAGE, crate::shaders::LIST_ROWS);
        let rows = Stage::new(device, &LIST_ROWS_STAGE, crate::shaders::LIST_ROWS);
        let forces = Stage::new(device, &LIST_FORCES_STAGE, crate::shaders::LIST_FORCES);
        let density = Stage::new(device, &LIST_DENSITY_STAGE, crate::shaders::LIST_DENSITY);
        let totals = Stage::new(device, &LIST_TOTALS_STAGE, crate::shaders::LIST_TOTALS);
        let fire = Stage::new(device, &LIST_FIRE_STAGE, crate::shaders::LIST_FIRE);
        Self {
            drift: drift.pipeline(device, "listed_drift"),
            extended_drift: drift.specialized(device, "listed_drift", &[("EXTENDED_DRIFT", 1.0)]),
            follow: drift.pipeline(device, "follow"),
            empty_cells: sort.pipeline(device, "empty_cells"),
            count_members: sort.pipeline(device, "count_members"),
            collect_members: sort.pipeline(device, "collect_members"),
            sort_members: sort.pipeline(device, "sort_members"),
            settle: settle.pipeline(device, "settle"),
            add_particles: totals.pipeline(device, "add_particles"),
            add_momenta: totals.pipeline(device, "add_momenta"),
            add_partials: totals.pipeline(device, "add_partials"),
            add_work: fire.pipeline(device, "add_work"),
            add_partial_work: fire.pipeline(device, "add_partial_work"),
            model: None,
            drift_stage: drift,
            sort_stage: sort,
            settle_stage: settle,
            rows_stage: rows,
            forces_stage: forces,
            density_stage: density,
            totals_stage: totals,
            fire_stage: fire,
        }
    }

    /// Specializes the forces for a table. Most numeric changes keep the pipelines. `fine_scalars`
    /// is that of the plan of the list.
    pub(crate) fn select(
        &mut self,
        device: &wgpu::Device,
        pair_table: &[PairInteractionGpu],
        precision: PairPrecision,
        fine_scalars: bool,
    ) {
        let constants = ListConstants::new(pair_table, precision, fine_scalars);
        let present = self.model.as_ref().map(|model| &model.constants);
        if present == Some(&constants) {
            return;
        }
        let species = constants.species;
        self.model = Some(ModelPipelines {
            fill_rows: self.rows_stage.specialized(device, "fill_rows", &[species]),
            // Other models never pay for this pipeline.
            density: precision.metals.then(|| {
                let constants = [species, precision.constant()];
                self.density_stage
                    .specialized(device, "listed_density", &constants)
            }),
            forces: self
                .forces_stage
                .specialized(device, "listed_forces", &constants.forces),
            constants,
        });
    }
}
