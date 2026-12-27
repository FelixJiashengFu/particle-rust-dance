//! Steps with a stored neighbor list, `simulation.neighborSkin`.
//!
//! The list holds every pair within its cutoff plus the skin. After each drift the shaders compare
//! the positions with those of the last build and build a new list when a particle has moved by
//! half the skin (Verlet, Phys. Rev. 159, 98, 1967, doi:10.1103/PhysRev.159.98). The passes of a
//! build are part of every step and return at once while the list lasts, so that the program never
//! waits for the decision.
//!
//! Between two builds the particles keep their places in `particles_a`, and nothing is sorted or
//! copied. All sums over pairs and particles are made of integers. They come out the same in any
//! order, and the time of a build therefore leaves no trace in the trajectory.

use hive_core::neighbor_range::NeighborRange;
use hive_core::{PairInteractionGpu, SimulationConfig};

use crate::compute::list_buffers::{ListBindGroups, ListStorage, COUNTERS_OFFSET};
use crate::compute::list_plan::{ListPlan, RowPlan};
use crate::compute::stages::listed::ListPipelines;
use crate::compute::PreparedBufferTransition;
use crate::readback::map_buffer_read_sync;

use super::row_probe::RowProbe;
use super::GpuSimulation;

/// State of the neighbor list for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeighborListInfo {
    /// How often the list was built since the simulation was loaded.
    pub builds: u64,
    /// Most neighbors that a particle has had within its cutoff and the skin.
    pub longest_row: u32,
    /// Neighbors that fit in a row. Particles with more search the cells in every step.
    pub row_capacity: u32,
}

/// The list of a running simulation.
pub(super) struct NeighborList {
    plan: ListPlan,
    storage: ListStorage,
    pub(super) groups: ListBindGroups,
    /// Whether the particles were replaced since the last build.
    pub(super) stale: bool,
    pub(super) probe: RowProbe,
    /// Whether longer rows were refused for lack of memory. Asking again would not help.
    out_of_memory: bool,
}

/// A list that fits the device, before anything of the running simulation changes.
pub(super) struct PreparedList {
    plan: ListPlan,
    storage: Option<ListStorage>,
}

impl NeighborList {
    /// Where earlier passes leave what the force pass continues from.
    pub(super) fn seeds(&self) -> &wgpu::Buffer {
        &self.storage.seeds
    }

    pub(super) fn fine_scalars(&self) -> bool {
        self.plan.fine_scalars
    }

    /// Largest force of a single potential.
    pub(super) fn force_cap(&self) -> f32 {
        self.plan.force_cap()
    }

    /// Total momentum and mass of the particles.
    pub(super) fn momentum(&self) -> &wgpu::Buffer {
        &self.storage.momentum
    }
}

impl PreparedBufferTransition {
    fn particle_cap(&self, current: usize) -> usize {
        match self {
            Self::Replace(buffers) => buffers.particle_cap,
            Self::Reuse { .. } => current,
        }
    }
}

impl GpuSimulation {
    /// Checks and allocates the list that `config` asks for, for the buffers after `transition`.
    pub(super) fn prepare_list(
        &self,
        config: &SimulationConfig,
        pair_table: &[PairInteractionGpu],
        particles: usize,
        transition: &PreparedBufferTransition,
    ) -> anyhow::Result<Option<PreparedList>> {
        let particle_cap = transition.particle_cap(self.buffers.particle_cap);
        self.prepare_list_for(config, pair_table, particles, particle_cap)
    }

    pub(super) fn prepare_list_for(
        &self,
        config: &SimulationConfig,
        pair_table: &[PairInteractionGpu],
        particles: usize,
        particle_cap: usize,
    ) -> anyhow::Result<Option<PreparedList>> {
        let Some(range) = NeighborRange::for_config(config, pair_table)? else {
            return Ok(None);
        };
        let present = self.list.as_ref().map(|list| list.plan.rows);
        let rows = match self.fixed_row_capacity {
            Some(capacity) => RowPlan {
                particle_cap,
                capacity,
            },
            None => {
                let limits = self.device.limits();
                let rows = RowPlan::new(config, &range, particles, particle_cap, &limits)?;
                // Rows that have grown with the particles stay as they are.
                present
                    .filter(|p| p.particle_cap == particle_cap && p.capacity >= rows.capacity)
                    .unwrap_or(rows)
            }
        };
        let plan = ListPlan::new(config, range, pair_table, rows);
        let reusable = self
            .list
            .as_ref()
            .is_some_and(|list| list.plan.fits_buffers_of(&plan));
        let storage = (!reusable)
            .then(|| ListStorage::new(&self.device, &plan))
            .transpose()?;
        Ok(Some(PreparedList { plan, storage }))
    }

    /// The list for a simulation that grows to `new_count` particles, and the capacity that it is
    /// for. Rows for `cap` particles may not fit where those for a few more particles do.
    pub(super) fn prepare_grown_list(
        &self,
        pair_table: &[PairInteractionGpu],
        new_count: usize,
        mut cap: usize,
    ) -> anyhow::Result<(usize, Option<PreparedList>)> {
        loop {
            match self.prepare_list_for(&self.effective_config, pair_table, new_count, cap) {
                Ok(list) => return Ok((cap, list)),
                Err(err) if cap <= new_count => return Err(err),
                Err(_) => cap = new_count + (cap - new_count) / 2,
            }
        }
    }

    /// Puts a prepared list in use, after the other buffers have been replaced. The list is still
    /// empty and gets built before the next forces. [`Self::upload_config_tables`] must follow,
    /// which chooses the pipelines and binds the Ewald sum to the new buffers.
    pub(super) fn install_list(&mut self, prepared: Option<PreparedList>) {
        let old = self.list.take();
        let Some(PreparedList { plan, storage }) = prepared else {
            return;
        };
        let Some(storage) = storage.or(old.map(|list| list.storage)) else {
            return;
        };
        let pipelines = self
            .list_pipelines
            .get_or_insert_with(|| ListPipelines::new(&self.device));
        storage.reset(&self.queue, &plan);
        self.list = Some(NeighborList {
            groups: ListBindGroups::new(&self.device, pipelines, &storage, &self.buffers),
            probe: RowProbe::new(&self.device),
            out_of_memory: false,
            plan,
            storage,
            stale: true,
        });
    }

    pub(super) fn uses_list(&self) -> bool {
        self.list.is_some()
    }

    /// Notes that the list no longer belongs to the particles in memory.
    pub(super) fn mark_list_stale(&mut self) {
        if let Some(list) = &mut self.list {
            list.stale = true;
        }
    }

    /// Builds and rows of the neighbor list, or `None` without one. Waits for the GPU.
    pub fn neighbor_list(&self) -> anyhow::Result<Option<NeighborListInfo>> {
        let Some(list) = &self.list else {
            return Ok(None);
        };
        self.health.ensure_sound()?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("list_counters_readback"),
            size: 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&list.storage.state, COUNTERS_OFFSET, &staging, 0, 8);
        self.queue.submit(Some(encoder.finish()));
        let [builds, longest_row]: [u32; 2] =
            map_buffer_read_sync(&self.device, &staging, "list_counters_readback", |data| {
                Ok(bytemuck::pod_read_unaligned(data))
            })?;
        Ok(Some(NeighborListInfo {
            builds: u64::from(builds),
            longest_row,
            row_capacity: list.plan.rows.capacity,
        }))
    }

    /// Fixes the number of neighbors that a row holds, or leaves it to the engine again. The
    /// number changes the speed and nothing else.
    #[doc(hidden)]
    pub fn set_neighbor_row_capacity(&mut self, capacity: Option<u32>) -> anyhow::Result<()> {
        self.fixed_row_capacity = capacity.map(|capacity| capacity.max(1));
        match capacity {
            Some(capacity) => self.resize_list_rows(capacity.max(1)),
            None => Ok(()),
        }
    }

    fn resize_list_rows(&mut self, capacity: u32) -> anyhow::Result<()> {
        let (Some(list), Some(pipelines)) = (&mut self.list, &self.list_pipelines) else {
            return Ok(());
        };
        let mut plan = list.plan.clone();
        plan.rows.capacity = capacity;
        list.storage.resize_rows(&self.device, &self.queue, &plan)?;
        list.plan = plan;
        list.groups = ListBindGroups::new(&self.device, pipelines, &list.storage, &self.buffers);
        list.stale = true;
        Ok(())
    }

    /// Makes the rows longer once some particle was seen to have more neighbors than fit.
    pub(super) fn adapt_list_rows(&mut self) {
        let Some(list) = &mut self.list else {
            return;
        };
        let Some(longest) = list.probe.take() else {
            return;
        };
        let rows = list.plan.rows;
        if longest <= rows.capacity || self.fixed_row_capacity.is_some() || list.out_of_memory {
            return;
        }
        let largest = list.plan.longest_grown_row(
            &self.effective_config,
            self.particle_count as usize,
            &self.device.limits(),
        );
        let wanted = RowPlan::rounded(rows.particle_cap, longest.saturating_add(longest / 8 + 8));
        let capacity = wanted.capacity.min(largest);
        if capacity <= rows.capacity {
            return;
        }
        if let Err(err) = self.resize_list_rows(capacity) {
            // The present rows still give all forces.
            log::warn!("Keeping short neighbor rows: {err:#}");
            if let Some(list) = &mut self.list {
                list.out_of_memory = true;
            }
        }
    }

    /// Lets the next batch report its longest row if the last report has arrived.
    pub(super) fn encode_row_probe(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(list) = &self.list {
            list.probe.encode(encoder, &list.storage.state);
        }
    }
}
