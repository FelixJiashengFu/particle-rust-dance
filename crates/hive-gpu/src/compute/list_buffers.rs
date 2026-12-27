//! GPU buffers of the stored neighbor list and the bind groups of its stages.

use std::num::NonZeroU64;

use hive_core::SimUniformsGpu;
use wgpu::util::DeviceExt;

use super::buffers::{allocate_or_err, create_rw_storage};
use super::list_plan::{ListPlan, RowPlan};
use super::stages::listed::{ListPipelines, Stage};
use super::GpuBuffers;

/// Bytes of `ListState` in `list_rows.wgsl`.
const STATE_BYTES: u64 = 48;
/// Offset of `[builds, longest]` in it.
pub(crate) const COUNTERS_OFFSET: u64 = 32;
/// Bytes for every 256 particles of `PartialWork` in `list_fire.wgsl`. The `Totals` of
/// `list_totals.wgsl` are smaller and use the same buffer.
const TOTALS_BYTES: u64 = 112;
/// No step has this number, so the gate starts closed.
const NO_STEP: u32 = u32::MAX;

/// Buffers that depend on nothing but the plan.
pub(crate) struct ListStorage {
    rows: wgpu::Buffer,
    sites: wgpu::Buffer,
    anchors: wgpu::Buffer,
    /// Names the step that needs a new list; see `common/list_gate.wgsl`.
    gate: wgpu::Buffer,
    open_gate: wgpu::Buffer,
    pub(crate) state: wgpu::Buffer,
    params: wgpu::Buffer,
    reach_sq: wgpu::Buffer,
    totals: wgpu::Buffer,
    /// What the force pass continues from, see `common/list_types.wgsl`.
    pub(crate) seeds: wgpu::Buffer,
    /// Total momentum and mass.
    pub(crate) momentum: wgpu::Buffer,
    /// `mode` of `list_forces.wgsl` for forces alone and for the end of a step.
    modes: [wgpu::Buffer; 2],
}

fn uniform(
    device: &wgpu::Device,
    label: &str,
    words: [u32; 4],
    more: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&words),
        usage: wgpu::BufferUsages::UNIFORM | more,
    })
}

impl ListStorage {
    pub(crate) fn new(device: &wgpu::Device, plan: &ListPlan) -> anyhow::Result<Self> {
        let RowPlan { particle_cap, .. } = plan.rows;
        let site_bytes = particle_cap as u64 * 16;
        let shared = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let none = wgpu::BufferUsages::empty();
        allocate_or_err(device, || {
            Ok(Self {
                rows: create_rw_storage(device, "list_rows", plan.rows.bytes(), false),
                sites: create_rw_storage(device, "list_sites", site_bytes, false),
                anchors: create_rw_storage(device, "list_anchors", site_bytes, false),
                gate: uniform(device, "list_gate", [NO_STEP, 0, 0, 0], shared),
                open_gate: uniform(device, "list_open_gate", [NO_STEP, 1, 0, 0], none),
                state: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("list_state"),
                    size: STATE_BYTES,
                    usage: wgpu::BufferUsages::UNIFORM | shared | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                params: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("list_params"),
                    size: std::mem::size_of_val(&plan.params()) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                reach_sq: create_rw_storage(
                    device,
                    "list_reach",
                    std::mem::size_of_val(plan.reach_sq()) as u64,
                    false,
                ),
                totals: create_rw_storage(
                    device,
                    "list_totals",
                    particle_cap.div_ceil(256) as u64 * TOTALS_BYTES,
                    false,
                ),
                seeds: create_rw_storage(device, "list_seeds", plan.seed_bytes(), false),
                momentum: create_rw_storage(device, "list_momentum", 16, false),
                modes: [0, 1].map(|step| uniform(device, "list_mode", [step, 0, 0, 0], none)),
            })
        })
    }

    /// Starts over with an empty list and the lengths of `plan`.
    pub(crate) fn reset(&self, queue: &wgpu::Queue, plan: &ListPlan) {
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&plan.params()));
        queue.write_buffer(&self.reach_sq, 0, bytemuck::cast_slice(plan.reach_sq()));
        queue.write_buffer(&self.state, 0, &[0; STATE_BYTES as usize]);
        queue.write_buffer(&self.gate, 0, bytemuck::bytes_of(&NO_STEP));
    }

    /// Replaces the rows by `rows` without touching the counters.
    pub(crate) fn resize_rows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &ListPlan,
    ) -> anyhow::Result<()> {
        self.rows = allocate_or_err(device, || {
            Ok(create_rw_storage(
                device,
                "list_rows",
                plan.rows.bytes(),
                false,
            ))
        })?;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&plan.params()));
        Ok(())
    }
}

/// Bind groups of the passes that build a list.
pub(crate) struct BuildGroups {
    pub(crate) sort: wgpu::BindGroup,
    pub(crate) settle: wgpu::BindGroup,
    pub(crate) rows: wgpu::BindGroup,
}

impl BuildGroups {
    fn new(
        bind: &impl Fn(&Stage, &[&wgpu::Buffer]) -> wgpu::BindGroup,
        pipelines: &ListPipelines,
        list: &ListStorage,
        b: &GpuBuffers,
        gate: &wgpu::Buffer,
    ) -> Self {
        Self {
            sort: bind(
                &pipelines.sort_stage,
                &[
                    gate,
                    &b.particles_a,
                    &b.aux_a,
                    &b.cell_counts,
                    &b.cell_offsets,
                    &b.cell_cursor,
                    &b.cell_items,
                    &b.particles_b,
                    &b.aux_b,
                ],
            ),
            settle: bind(
                &pipelines.settle_stage,
                &[
                    gate,
                    &list.state,
                    &list.sites,
                    &b.particles_b,
                    &b.aux_b,
                    &b.particles_a,
                    &b.aux_a,
                    &list.anchors,
                ],
            ),
            rows: bind(
                &pipelines.rows_stage,
                &[
                    gate,
                    &list.params,
                    &list.state,
                    &list.sites,
                    &b.cell_offsets,
                    &list.reach_sq,
                    &list.rows,
                ],
            ),
        }
    }
}

pub(crate) struct ListBindGroups {
    pub(crate) drift: wgpu::BindGroup,
    /// For a build when the list is due, and for one in any case.
    pub(crate) build: [BuildGroups; 2],
    /// For forces alone, and for the end of a step.
    pub(crate) forces: [wgpu::BindGroup; 2],
    pub(crate) density: wgpu::BindGroup,
    pub(crate) totals: wgpu::BindGroup,
    /// Like `totals`, but the result goes to [`ListStorage::momentum`].
    pub(crate) momentum: wgpu::BindGroup,
    /// Leaves the sums of a minimization where `fire.wgsl` reads them.
    pub(crate) work: wgpu::BindGroup,
}

impl ListBindGroups {
    pub(crate) fn new(
        device: &wgpu::Device,
        pipelines: &ListPipelines,
        list: &ListStorage,
        buffers: &GpuBuffers,
    ) -> Self {
        let uniforms = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &buffers.uniform_ring,
            offset: 0,
            size: NonZeroU64::new(std::mem::size_of::<SimUniformsGpu>() as u64),
        });
        let bind = |stage: &Stage, rest: &[&wgpu::Buffer]| {
            let resources: Vec<_> = std::iter::once(uniforms.clone())
                .chain(rest.iter().map(|buffer| buffer.as_entire_binding()))
                .collect();
            stage.bind(device, &resources)
        };
        let b = buffers;
        Self {
            drift: bind(
                &pipelines.drift_stage,
                &[
                    &b.particles_a,
                    &b.aux_a,
                    &b.species,
                    &list.params,
                    &list.state,
                    &list.sites,
                    &list.anchors,
                    &list.gate,
                ],
            ),
            build: [&list.gate, &list.open_gate]
                .map(|gate| BuildGroups::new(&bind, pipelines, list, buffers, gate)),
            forces: [0, 1].map(|mode| {
                bind(
                    &pipelines.forces_stage,
                    &[
                        &list.params,
                        &list.state,
                        &list.modes[mode],
                        &b.particles_a,
                        &b.virial,
                        &list.sites,
                        &list.rows,
                        &b.cell_offsets,
                        &b.species,
                        &b.pair_table,
                        &list.seeds,
                    ],
                )
            }),
            density: bind(
                &pipelines.density_stage,
                &[
                    &list.params,
                    &list.state,
                    &list.sites,
                    &list.rows,
                    &b.cell_offsets,
                    &b.pair_table,
                    &list.seeds,
                ],
            ),
            totals: bind(
                &pipelines.totals_stage,
                &[&b.particles_a, &b.virial, &list.totals, &b.stats_out],
            ),
            momentum: bind(
                &pipelines.totals_stage,
                &[&b.particles_a, &b.virial, &list.totals, &list.momentum],
            ),
            work: bind(
                &pipelines.fire_stage,
                &[&b.particles_a, &list.totals, &b.partial_stats],
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Name and offset of every member, and the size of the whole.
    fn layout(source: &str, name: &str) -> (Vec<(String, u32)>, u32) {
        let module = naga::front::wgsl::parse_str(source).expect("shader");
        let found = module.types.iter().find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some(name) => {
                let member = |m: &naga::StructMember| (m.name.clone().unwrap(), m.offset);
                Some((members.iter().map(member).collect(), *span))
            }
            _ => None,
        });
        found.unwrap_or_else(|| panic!("no struct {name}"))
    }

    #[test]
    fn the_buffers_have_the_layout_that_the_shaders_expect() {
        let shaders = crate::shaders::ALL.iter().filter(|(name, source)| {
            name.starts_with("list_") && source.contains("struct ListParams")
        });
        for (_, source) in shaders {
            let (members, bytes) = layout(source, "ListParams");
            let expected = [("shape", 0), ("reach", 16), ("units", 32)];
            assert_eq!(members, expected.map(|(name, at)| (name.to_string(), at)));
            assert_eq!(
                bytes as usize,
                std::mem::size_of::<super::super::list_plan::ListParamsGpu>()
            );
        }
        // Passes that only read the state bind it as a uniform and see its first members.
        let (state, bytes) = layout(crate::shaders::LIST_ROWS, "ListState");
        let (built, _) = layout(crate::shaders::LIST_FORCES, "BuiltList");
        assert_eq!(state[..2], built[..]);
        assert_eq!(state[2], ("builds".into(), COUNTERS_OFFSET as u32));
        assert_eq!(state[3], ("longest".into(), COUNTERS_OFFSET as u32 + 4));
        assert_eq!(u64::from(bytes), STATE_BYTES);
        let (_, totals) = layout(crate::shaders::LIST_TOTALS, "Totals");
        let (_, work) = layout(crate::shaders::LIST_FIRE, "PartialWork");
        assert_eq!(u64::from(work), TOTALS_BYTES);
        assert!(totals < work);
    }
}
