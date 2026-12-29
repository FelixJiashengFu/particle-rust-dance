//! Pair searches that need no dense table of empty cells.
use super::{pos_to_cell_coords, storage_key, SpatialGrid};
use crate::{AuxParticleGpu, BoundaryMode, CpuEngine, ParticleGpu, SimulationConfig};
use rayon::prelude::*;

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
        self.sparse.clear();
        self.cell_starts.clear();
        self.cell_ends.clear();
        self.sorted_cell_coords.clear();
        self.keys.clear();
        let mut last = None;
        for (i, &packed) in self.radix_buf_a.iter().enumerate() {
            let key = (packed >> 32) as usize;
            let index = packed as u32;
            if last != Some(key) {
                self.sparse.insert(key, self.cell_starts.len());
                self.cell_starts.push(i as u32);
                if last.is_some() {
                    self.cell_ends.push(i as u32);
                }
                last = Some(key);
            }
            self.keys.push(index);
            self.sorted_cell_coords
                .push(coords(&particles[index as usize]));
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
