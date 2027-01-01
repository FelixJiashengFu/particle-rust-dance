#[cfg(test)]
use std::ops::ControlFlow;

use glam::Vec3;
use rayon::prelude::*;

use crate::config::{BoundaryMode, SimulationConfig, MAX_GRID_CELLS};
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};

mod alternatives;
mod images;
mod neighbors;
mod radix;
use radix::{
    build_cell_bounds_parallel, prefix_sum_radix_hist, scatter_radix_pass, RADIX_BITS,
    RADIX_BUCKETS, RADIX_MASK,
};

/// Minimum particle count to enable parallel spatial grid hashing, counting, and scatter.
/// Below this threshold, serial counting sort avoids thread synchronization overhead.
const PARALLEL_GRID_THRESHOLD: usize = 16_384;

/// Upper bound on histogram chunks so `radix_hist` stays capped at 64 KiB (`32 * 512 * 4` bytes)
/// and force chunk scratch stays bounded.
pub(super) const MAX_HISTOGRAM_CHUNKS: usize = 32;

#[inline]
fn wrap_coord(x: f32, size: f32) -> f32 {
    let s = size.max(1e-3);
    let w = x - (x / s).floor() * s;
    w.clamp(0.0, (s - 1e-6).max(0.0))
}

#[inline]
pub(super) fn pos_to_cell_coords(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> [i32; 3] {
    let px = if is_pbc {
        wrap_coord(pos[0], box_size[0])
    } else {
        pos[0]
    };
    let py = if is_pbc {
        wrap_coord(pos[1], box_size[1])
    } else {
        pos[1]
    };
    let pz = if is_3d {
        if is_pbc {
            wrap_coord(pos[2], box_size[2])
        } else {
            pos[2]
        }
    } else {
        0.0
    };

    let cx = ((px / cell_size[0]).floor() as i32).clamp(0, cells[0] as i32 - 1);
    let cy = ((py / cell_size[1]).floor() as i32).clamp(0, cells[1] as i32 - 1);
    let cz = if is_3d {
        ((pz / cell_size[2]).floor() as i32).clamp(0, cells[2] as i32 - 1)
    } else {
        0
    };
    [cx, cy, cz]
}

#[inline]
pub(crate) fn pos_to_cell_id(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> usize {
    let [cx, cy, cz] = pos_to_cell_coords(pos, box_size, cell_size, cells, is_3d, is_pbc);
    (cx as usize)
        + (cy as usize) * (cells[0] as usize)
        + (cz as usize) * (cells[0] as usize) * (cells[1] as usize)
}

#[inline]
pub(super) fn min_image_vec(
    a: Vec3,
    b: Vec3,
    box_arr: [f32; 3],
    inv_box: [f32; 3],
    is_3d: bool,
    is_pbc: bool,
    compensated: bool,
) -> Vec3 {
    let mut d = a - b;
    if !is_3d {
        d.z = 0.0;
    }
    if is_pbc {
        if compensated {
            // Across a face, translate the coordinate nearest the high
            // edge first. Forming a-b before subtracting L loses low bits
            // from the smaller coordinate in a large periodic cell.
            let component = |k: usize| {
                let shift = (d[k] * inv_box[k]).round() * box_arr[k];
                (a[k] - shift.max(0.0)) - (b[k] + shift.min(0.0))
            };
            return Vec3::new(
                component(0),
                component(1),
                if is_3d { component(2) } else { 0.0 },
            );
        }
        d.x -= (d.x * inv_box[0]).round() * box_arr[0];
        d.y -= (d.y * inv_box[1]).round() * box_arr[1];
        if is_3d {
            d.z -= (d.z * inv_box[2]).round() * box_arr[2];
        }
    }
    d
}

/// What decides the order of two particles when their order in memory must leave no trace: the
/// persistent number, and in frames that repeat a number the position and the velocity.
pub(super) fn storage_key(p: &ParticleGpu) -> (u32, [[u32; 4]; 2]) {
    let bits = [p.pos_radius, p.vel_inv_mass].map(|v| v.map(f32::to_bits));
    (p.meta[1], bits)
}

/// Persistent spatial grid workspace partitioning sorted particle buffers by grid cell.
pub(super) struct SpatialGrid {
    pub(super) engine: super::CpuEngine,
    sparse: alternatives::SparseIndex,
    shared_images: bool,
    direct_count: usize,
    box_size: [f32; 3],
    inv_box: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    cell_starts: Vec<u32>,
    cell_ends: Vec<u32>,
    /// Cached 3D cell coordinates `(cx, cy, cz)` for each sorted particle index.
    sorted_cell_coords: Vec<[i32; 3]>,
    /// Compact per-particle cell key (`u32`, safe since `total_cells <= MAX_GRID_CELLS`).
    keys: Vec<u32>,
    /// Per-cell counts / write cursors reused on the serial path.
    counts: Vec<u32>,
    /// Packed `(cid << 32) | orig_idx` ping-pong buffers for 2-pass 9-bit parallel LSD radix sort.
    radix_buf_a: Vec<u64>,
    radix_buf_b: Vec<u64>,
    /// Flattened per-chunk 512-bucket histograms (`actual_chunks * 512`, capped at 64 KiB).
    radix_hist: Vec<u32>,
    /// Reusable double buffer for sorted `ParticleGpu` records.
    scratch_particles: Vec<ParticleGpu>,
    /// Reusable double buffer for sorted `AuxParticleGpu` records.
    scratch_aux: Vec<AuxParticleGpu>,
}

#[derive(Copy, Clone)]
pub(super) enum VisitOrder {
    Reactions(f32),
    Full,
    Half(usize),
}

impl SpatialGrid {
    #[cfg(test)]
    pub(super) fn cells(&self) -> [u32; 3] {
        self.cells
    }

    #[inline]
    pub(super) fn inv_box(&self) -> [f32; 3] {
        self.inv_box
    }

    pub(super) fn for_engine(engine: super::CpuEngine) -> Self {
        Self {
            engine,
            sparse: Default::default(),
            shared_images: false,
            direct_count: 0,
            box_size: [1.0; 3],
            inv_box: [1.0; 3],
            cell_size: [1.0; 3],
            cells: [1, 1, 1],
            cell_starts: Vec::new(),
            cell_ends: Vec::new(),
            sorted_cell_coords: Vec::new(),
            keys: Vec::new(),
            counts: Vec::new(),
            radix_buf_a: Vec::new(),
            radix_buf_b: Vec::new(),
            radix_hist: Vec::new(),
            scratch_particles: Vec::new(),
            scratch_aux: Vec::new(),
        }
    }

    pub(super) fn rebuild(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
    ) {
        if self.engine == super::CpuEngine::Grid {
            self.rebuild_with_threshold(particles, aux, cfg, PARALLEL_GRID_THRESHOLD);
        } else {
            self.rebuild_alternative(particles, aux, cfg);
        }
        self.shared_images = self.can_share_images(particles, cfg);
    }

    /// Follows a change of the box while the particles keep their cells.
    pub(super) fn set_box(&mut self, cfg: &SimulationConfig) {
        let is_3d = cfg.simulation.three_dimensions;
        let edges = cfg.simulation.size.as_array(is_3d);
        self.box_size = [edges[0], edges[1], if is_3d { edges[2] } else { 1.0 }];
        self.inv_box = self.box_size.map(|edge| 1.0 / edge);
        self.cell_size = std::array::from_fn(|k| self.box_size[k] / self.cells[k] as f32);
    }

    /// Orders the particles of every cell by their persistent number. The order in memory then
    /// follows from the positions alone and not from the history of the run.
    pub(super) fn order_cells_by_id(
        &self,
        particles: &mut [ParticleGpu],
        aux: &mut [AuxParticleGpu],
    ) {
        let n = particles.len();
        let residuals = aux.len() > n;
        for (&start, &end) in self.cell_starts.iter().zip(&self.cell_ends) {
            for i in start as usize + 1..end as usize {
                let mut k = i;
                while k > start as usize
                    && storage_key(&particles[k - 1]) > storage_key(&particles[k])
                {
                    particles.swap(k - 1, k);
                    aux.swap(k - 1, k);
                    if residuals {
                        aux.swap(n + 2 * k - 2, n + 2 * k);
                        aux.swap(n + 2 * k - 1, n + 2 * k + 1);
                    }
                    k -= 1;
                }
            }
        }
    }

    fn rebuild_with_threshold(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
        parallel_threshold: usize,
    ) {
        let (cell_size, cells) = cfg.effective_grid();
        let max_cells = MAX_GRID_CELLS as usize;
        let total_cells = (cells[0] as usize)
            .checked_mul(cells[1] as usize)
            .and_then(|xy| xy.checked_mul(cells[2] as usize))
            .unwrap_or(max_cells)
            .clamp(1, max_cells);
        let n = particles.len();
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let box_size = [box_arr[0], box_arr[1], if is_3d { box_arr[2] } else { 1.0 }];

        self.box_size = box_size;
        self.inv_box = [1.0 / box_size[0], 1.0 / box_size[1], 1.0 / box_size[2]];
        self.cell_size = cell_size;
        self.cells = cells;

        if self.cell_starts.len() != total_cells {
            self.cell_starts.resize(total_cells, 0);
            self.cell_ends.resize(total_cells, 0);
            self.counts.resize(total_cells, 0);
        }
        if self.sorted_cell_coords.len() != n {
            self.sorted_cell_coords.resize(n, [0; 3]);
        }
        if self.keys.len() != n {
            self.keys.resize(n, 0);
        }
        if self.scratch_particles.len() != n {
            self.scratch_particles.resize(n, ParticleGpu::default());
        }
        if self.scratch_aux.len() != aux.len() {
            self.scratch_aux
                .resize(aux.len(), AuxParticleGpu::default());
        }

        if n == 0 {
            self.cell_starts.fill(0);
            self.cell_ends.fill(0);
            return;
        }

        let num_threads = rayon::current_num_threads();
        if n < parallel_threshold || num_threads <= 1 {
            self.rebuild_serial(particles, aux, total_cells, is_3d, is_pbc);
        } else {
            self.rebuild_parallel(particles, aux, total_cells, num_threads, is_3d, is_pbc);
        }

        self.populate_sorted_cell_coords(total_cells);

        std::mem::swap(particles, &mut self.scratch_particles);
        std::mem::swap(aux, &mut self.scratch_aux);
    }

    fn populate_sorted_cell_coords(&mut self, total_cells: usize) {
        let nx = self.cells[0] as i32;
        let ny = self.cells[1] as i32;
        let mut cx = 0i32;
        let mut cy = 0i32;
        let mut cz = 0i32;
        for c in 0..total_cells {
            let start = self.cell_starts[c] as usize;
            let end = self.cell_ends[c] as usize;
            if start < end {
                self.sorted_cell_coords[start..end].fill([cx, cy, cz]);
            }
            cx += 1;
            if cx == nx {
                cx = 0;
                cy += 1;
                if cy == ny {
                    cy = 0;
                    cz += 1;
                }
            }
        }
    }

    fn rebuild_serial(
        &mut self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        total_cells: usize,
        is_3d: bool,
        is_pbc: bool,
    ) {
        let box_size = self.box_size;
        let cell_size = self.cell_size;
        let cells = self.cells;

        self.counts.fill(0);
        for (p, key) in particles.iter().zip(self.keys.iter_mut()) {
            let cid = pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
            *key = cid as u32;
            self.counts[cid] += 1;
        }

        let mut offset = 0u32;
        for c in 0..total_cells {
            self.cell_starts[c] = offset;
            offset += self.counts[c];
            self.cell_ends[c] = offset;
            // Reuse `self.counts` in place as write cursors.
            self.counts[c] = self.cell_starts[c];
        }

        for i in 0..particles.len() {
            let c = self.keys[i] as usize;
            let dst = self.counts[c] as usize;
            self.counts[c] += 1;
            self.scratch_particles[dst] = particles[i];
            self.scratch_aux[dst] = aux[i];
            let n = particles.len();
            if aux.len() > n {
                self.scratch_aux[n + 2 * dst] = aux[n + 2 * i];
                self.scratch_aux[n + 2 * dst + 1] = aux[n + 2 * i + 1];
            }
        }
    }

    fn rebuild_parallel(
        &mut self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        total_cells: usize,
        num_threads: usize,
        is_3d: bool,
        is_pbc: bool,
    ) {
        let n = particles.len();
        assert!(n <= u32::MAX as usize, "particle count exceeds u32 index");
        let box_size = self.box_size;
        let cell_size = self.cell_size;
        let cells = self.cells;

        // Stable 2-pass 9-bit parallel LSD radix sort over packed `(cid << 32) | orig_idx`.
        // Histogram memory is capped at `MAX_HISTOGRAM_CHUNKS * 512 * 4 = 64 KiB`.
        let num_chunks = num_threads.clamp(2, MAX_HISTOGRAM_CHUNKS).min(n);
        let chunk_size = n.div_ceil(num_chunks);
        let actual_chunks = n.div_ceil(chunk_size);
        let hist_len = actual_chunks * RADIX_BUCKETS;
        if self.radix_buf_a.len() != n {
            self.radix_buf_a.resize(n, 0);
        }
        if self.radix_buf_b.len() != n {
            self.radix_buf_b.resize(n, 0);
        }
        if self.radix_hist.len() != hist_len {
            self.radix_hist.resize(hist_len, 0);
        }

        // Pass 1A: Hash particles in parallel, pack `(cid << 32) | i` into `radix_buf_a`,
        // and accumulate per-chunk histograms on the low 9-bit digit (`cid & 0x1FF`).
        particles
            .par_chunks(chunk_size)
            .enumerate()
            .zip(self.radix_buf_a.par_chunks_mut(chunk_size))
            .zip(self.radix_hist.par_chunks_mut(RADIX_BUCKETS))
            .for_each(|(((chunk_idx, p_chunk), buf_chunk), hist)| {
                hist.fill(0);
                let base = chunk_idx * chunk_size;
                for (local_i, (p, slot)) in p_chunk.iter().zip(buf_chunk.iter_mut()).enumerate() {
                    let cid =
                        pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
                    *slot = ((cid as u64) << 32) | ((base + local_i) as u64);
                    hist[cid & RADIX_MASK] += 1;
                }
            });

        // Pass 1B & 1C: Exclusive prefix sum and stable scatter `radix_buf_a -> radix_buf_b`.
        prefix_sum_radix_hist(&mut self.radix_hist, actual_chunks);
        scatter_radix_pass(
            &self.radix_buf_a,
            &mut self.radix_buf_b,
            &mut self.radix_hist,
            chunk_size,
            32,
        );

        // Pass 2: High 9-bit digit (`(cid >> 9) & 0x1FF`), skipped when 9 bits cover all cells.
        let sorted: &[u64] = if total_cells <= RADIX_BUCKETS {
            &self.radix_buf_b
        } else {
            let high_shift = 32 + RADIX_BITS;
            self.radix_buf_b
                .par_chunks(chunk_size)
                .zip(self.radix_hist.par_chunks_mut(RADIX_BUCKETS))
                .for_each(|(src_chunk, hist)| {
                    hist.fill(0);
                    for &entry in src_chunk {
                        let bucket = ((entry >> high_shift) as usize) & RADIX_MASK;
                        hist[bucket] += 1;
                    }
                });
            prefix_sum_radix_hist(&mut self.radix_hist, actual_chunks);
            scatter_radix_pass(
                &self.radix_buf_b,
                &mut self.radix_buf_a,
                &mut self.radix_hist,
                chunk_size,
                high_shift,
            );
            &self.radix_buf_a
        };

        // Gather particles and aux in parallel using the sorted original indices.
        self.scratch_particles
            .par_iter_mut()
            .zip(self.scratch_aux.par_iter_mut())
            .zip(sorted.par_iter())
            .for_each(|((dst_p, dst_a), &entry)| {
                let src_idx = (entry as u32) as usize;
                *dst_p = particles[src_idx];
                *dst_a = aux[src_idx];
            });
        let n = particles.len();
        if aux.len() > n {
            self.scratch_aux[n..]
                .par_chunks_exact_mut(2)
                .zip(sorted.par_iter())
                .with_min_len(512)
                .for_each(|(dst, &entry)| {
                    let src = n + 2 * (entry as u32) as usize;
                    dst.copy_from_slice(&aux[src..src + 2]);
                });
        }

        // Populate `cell_starts` and `cell_ends` in one parallel pass over cell boundaries.
        build_cell_bounds_parallel(
            sorted,
            &mut self.cell_starts,
            &mut self.cell_ends,
            total_cells,
        );
    }
}

#[cfg(test)]
mod tests;
