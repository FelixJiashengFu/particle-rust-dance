//! Periodic image shared by all pairs in two neighboring cells.
use super::{BoundaryMode, ParticleGpu, SimulationConfig, SpatialGrid, Vec3};
use crate::CpuEngine;

impl SpatialGrid {
    pub(super) fn can_share_images(
        &self,
        particles: &[ParticleGpu],
        cfg: &SimulationConfig,
    ) -> bool {
        let s = &cfg.simulation;
        if s.boundary != BoundaryMode::Periodic || self.engine == CpuEngine::Direct {
            return false;
        }
        if !s.uses_neighbor_list()
            && (s.compensated_drift
                || cfg.pairwise.is_empty()
                || !cfg.pairwise.iter().all(|p| {
                    matches!(
                        p.kind,
                        crate::ForceKind::LennardJones | crate::ForceKind::Morse
                    )
                }))
        {
            return false;
        }
        // Two adjacent cells span at most 2/5 of a box, safely short of the half-box
        // tie even with binning roundoff. Imported coordinates can be outside the
        // box, in which case a cell index alone can't identify the image.
        let dim = if s.three_dimensions { 3 } else { 2 };
        if (0..dim).any(|k| self.cells[k] < 5 || self.box_size[k] < 1e-3) {
            return false;
        }
        let [lx, ly, lz] = self.box_size;
        particles.iter().all(|p| {
            let [x, y, z, _] = p.pos_radius;
            (0.0..lx).contains(&x)
                && (0.0..ly).contains(&y)
                && (!s.three_dimensions || (0.0..lz).contains(&z))
        })
    }

    /// Only valid for a fresh grid and adjacent cells. Subtract the shift *after*
    /// forming the separation so that the rounded displacement stays unchanged.
    #[inline(always)]
    pub(in crate::cpu_sim) fn image(&self, i: usize, j: usize) -> Option<Vec3> {
        if !self.shared_images {
            return None;
        }
        let a = self.sorted_cell_coords[i];
        let b = self.sorted_cell_coords[j];
        let shift = |k: usize| {
            let diff = a[k] - b[k];
            if diff > 1 {
                self.box_size[k]
            } else if diff < -1 {
                -self.box_size[k]
            } else {
                0.0
            }
        };
        Some(Vec3::new(shift(0), shift(1), shift(2)))
    }
}
