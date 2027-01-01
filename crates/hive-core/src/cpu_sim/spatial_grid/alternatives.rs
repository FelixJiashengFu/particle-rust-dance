//! Pair searches that keep ranges only for occupied cells.
use super::{pos_to_cell_coords, storage_key, SpatialGrid};
use crate::{AuxParticleGpu, BoundaryMode, CpuEngine, ParticleGpu, SimulationConfig};
use rayon::prelude::*;

/// Each group of 64 cells shares a presence mask and an offset into the sorted
/// occupied ranges. At the grid limit the whole directory fits in 64 KiB.
#[derive(Clone, Copy, Default)]
struct Block {
    bits: u64,
    first: u32,
}

#[derive(Default)]
pub(super) struct SparseIndex(Vec<Block>);

impl SparseIndex {
    fn reset(&mut self, cells: usize) {
        self.0.clear();
        self.0.resize(cells.div_ceil(64), Block::default());
    }

    /// Called exactly once per occupied key, in ascending order.
    fn append(&mut self, key: usize, slot: usize) {
        let block = &mut self.0[key >> 6];
        if block.bits == 0 {
            block.first = slot as u32;
        }
        block.bits |= 1u64 << (key & 63);
    }

    #[inline]
    pub(super) fn slot(&self, key: usize) -> Option<usize> {
        let block = self.0[key >> 6];
        let bit = 1u64 << (key & 63);
        (block.bits & bit != 0)
            .then(|| (block.first + (block.bits & (bit - 1)).count_ones()) as usize)
    }
}

impl SpatialGrid {
    pub(super) fn rebuild_alternative(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
    ) {
        let n = particles.len();
        let s = &cfg.simulation;
        let periodic = s.boundary == BoundaryMode::Periodic;
        self.cells = cfg.effective_grid_cells();
        self.set_box(cfg);
        if self.engine == CpuEngine::Direct {
            self.direct_count = n;
            if s.uses_neighbor_list() {
                // List checkpoints restore records in ID order. Give tied reactions the
                // same priority both before and after the checkpoint.
                self.keys.clear();
                self.keys.extend(0..n as u32);
                self.keys
                    .sort_by_key(|&i| storage_key(&particles[i as usize]));
                self.gather(particles, aux);
            }
            return;
        }

        // The low half makes the order within each cell stable, even with a parallel sort.
        let (edges, widths, cells) = (self.box_size, self.cell_size, self.cells);
        let coords = |p: &ParticleGpu| {
            pos_to_cell_coords(
                p.pos_radius,
                edges,
                widths,
                cells,
                s.three_dimensions,
                periodic,
            )
        };
        self.radix_buf_a.clear();
        self.radix_buf_a
            .extend(particles.iter().enumerate().map(|(i, p)| {
                let [x, y, z] = coords(p).map(|c| c as u32);
                let key = x + cells[0] * (y + cells[1] * z);
                (u64::from(key) << 32) | i as u64
            }));
        self.radix_buf_a.par_sort_unstable();
        self.sparse
            .reset(cells.into_iter().product::<u32>() as usize);
        self.cell_starts.clear();
        self.cell_ends.clear();
        self.sorted_cell_coords.clear();
        self.keys.clear();
        let mut last = None;
        let mut current_coords = [0; 3];
        for (i, &packed) in self.radix_buf_a.iter().enumerate() {
            let key = (packed >> 32) as usize;
            let index = packed as u32;
            if last != Some(key) {
                self.sparse.append(key, self.cell_starts.len());
                let row = key as u32 / cells[0];
                current_coords =
                    [key as u32 % cells[0], row % cells[1], row / cells[1]].map(|v| v as i32);
                self.cell_starts.push(i as u32);
                if last.is_some() {
                    self.cell_ends.push(i as u32);
                }
                last = Some(key);
            }
            self.keys.push(index);
            self.sorted_cell_coords.push(current_coords);
        }
        if last.is_some() {
            self.cell_ends.push(n as u32);
        }
        self.gather(particles, aux);
    }

    fn gather(&mut self, particles: &mut Vec<ParticleGpu>, aux: &mut Vec<AuxParticleGpu>) {
        let n = particles.len();
        self.scratch_particles.clear();
        self.scratch_aux.clear();
        for &index in &self.keys {
            self.scratch_particles.push(particles[index as usize]);
            self.scratch_aux.push(aux[index as usize]);
        }
        if aux.len() > n {
            for &index in &self.keys {
                let start = n + 2 * index as usize;
                self.scratch_aux.extend_from_slice(&aux[start..start + 2]);
            }
        }
        std::mem::swap(particles, &mut self.scratch_particles);
        std::mem::swap(aux, &mut self.scratch_aux);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupied_ranks_follow_sorted_keys_after_shrinking_and_growing() {
        let mut index = SparseIndex::default();
        for cells in [
            crate::config::MAX_GRID_CELLS as usize,
            63,
            1,
            64,
            65,
            193,
            0,
            129,
        ] {
            for stride in [1, 7, 64, 131] {
                index.reset(cells);
                let keys: Vec<_> = (0..cells)
                    .filter(|&i| i % stride == 0 || i % 64 == 63)
                    .collect();
                for (slot, &key) in keys.iter().enumerate() {
                    index.append(key, slot);
                }
                for key in 0..cells {
                    assert_eq!(index.slot(key), keys.binary_search(&key).ok());
                }
            }
        }
    }
}
