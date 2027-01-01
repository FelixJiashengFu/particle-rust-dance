//! Cell traversal shared by scalar forces, vectorized forces and reactions.
use super::{SpatialGrid, VisitOrder};
use std::ops::ControlFlow;

/// Precomputes the 1 to 3 valid strided neighbor cell offsets along a single axis
/// without integer division, preserving exact `-1, 0, +1` (or `0`, `0, +1` for small PBC) order.
#[inline]
fn axis_neighbor_cells(coord: i32, nc: i32, stride: usize, is_pbc: bool) -> ([usize; 3], usize) {
    if is_pbc {
        if nc == 1 {
            ([0, 0, 0], 1)
        } else if nc == 2 {
            let n0 = coord as usize * stride;
            let n1 = (if coord + 1 == nc { 0 } else { coord + 1 }) as usize * stride;
            ([n0, n1, 0], 2)
        } else {
            let nm = (if coord == 0 { nc - 1 } else { coord - 1 }) as usize * stride;
            let n0 = coord as usize * stride;
            let np = (if coord + 1 == nc { 0 } else { coord + 1 }) as usize * stride;
            ([nm, n0, np], 3)
        }
    } else {
        let mut out = [0usize; 3];
        let mut len = 0usize;
        if coord > 0 {
            out[len] = (coord - 1) as usize * stride;
            len += 1;
        }
        out[len] = coord as usize * stride;
        len += 1;
        if coord + 1 < nc {
            out[len] = (coord + 1) as usize * stride;
            len += 1;
        }
        (out, len)
    }
}

impl SpatialGrid {
    #[inline]
    fn cell_slot(&self, cell: usize) -> Option<usize> {
        if self.engine == crate::CpuEngine::Sparse {
            self.sparse.slot(cell)
        } else {
            Some(cell)
        }
    }

    /// Visits every particle index `j` in the requested neighborhood of sorted
    /// particle `particle_idx`, stopping early if `visit` returns `ControlFlow::Break(())`.
    #[inline]
    pub(in crate::cpu_sim) fn for_each_neighbor<F>(
        &self,
        particle_idx: usize,
        is_3d: bool,
        is_pbc: bool,
        order: VisitOrder,
        mut visit: F,
    ) where
        F: FnMut(usize) -> ControlFlow<()>,
    {
        self.for_each_neighbor_range(particle_idx, is_3d, is_pbc, order, |range| {
            for j in range {
                visit(j)?;
            }
            ControlFlow::Continue(())
        });
    }

    /// Preserves the scalar visitor's order while exposing each contiguous cell range.
    #[inline]
    pub(in crate::cpu_sim) fn for_each_neighbor_range(
        &self,
        particle_idx: usize,
        is_3d: bool,
        is_pbc: bool,
        order: VisitOrder,
        mut visit: impl FnMut(std::ops::Range<usize>) -> ControlFlow<()>,
    ) {
        if self.engine == crate::CpuEngine::Direct {
            let start = match order {
                VisitOrder::Half(i) => i + 1,
                _ => 0,
            };
            if start < self.direct_count {
                let _ = visit(start..self.direct_count);
            }
            return;
        }
        let c = self.sorted_cell_coords[particle_idx];
        if let VisitOrder::Reactions(cutoff) = order {
            self.reaction_ranges(c, cutoff, is_pbc, visit);
            return;
        }
        let nx = self.cells[0] as usize;
        let ny = self.cells[1] as usize;
        let stride_y = nx;
        let stride_z = nx * ny;
        let (xs, x_len) = axis_neighbor_cells(c[0], self.cells[0] as i32, 1, is_pbc);
        let (ys, y_len) = axis_neighbor_cells(c[1], self.cells[1] as i32, stride_y, is_pbc);
        let (zs, z_len) = if is_3d {
            axis_neighbor_cells(c[2], self.cells[2] as i32, stride_z, is_pbc)
        } else {
            ([0; 3], 1)
        };

        // Keep x/y/z order for force and coordination sums to preserve rounding.
        let (outer, inner) = (&xs[..x_len], &zs[..z_len]);
        let center = (c[0] as usize) + (c[1] as usize) * stride_y + (c[2] as usize) * stride_z;
        for &a in outer {
            for &cy in &ys[..y_len] {
                let ab = a + cy;
                for &b in inner {
                    let nc = ab + b;
                    if matches!(order, VisitOrder::Half(_)) && nc < center {
                        continue;
                    }
                    let Some(slot) = self.cell_slot(nc) else {
                        continue;
                    };
                    let start = match order {
                        VisitOrder::Half(i) if nc == center => i + 1,
                        _ => self.cell_starts[slot] as usize,
                    };
                    let end = self.cell_ends[slot] as usize;
                    if start < end && visit(start..end).is_break() {
                        return;
                    }
                }
            }
        }
    }

    /// Reactions consume random draws in z/y/x order. Search as far as the longest
    /// cutoff, visiting each periodic image at most once, even in a one-cell box.
    fn reaction_ranges(
        &self,
        center: [i32; 3],
        cutoff: f32,
        periodic: bool,
        mut visit: impl FnMut(std::ops::Range<usize>) -> ControlFlow<()>,
    ) {
        let axis = |k: usize| {
            let n = self.cells[k] as i32;
            let c = center[k];
            // Distances at the cutoff are included. Binning and subtracting coordinates
            // near an edge can round in opposite directions by a few ULPs of the box.
            let reach = cutoff / self.cell_size[k] + 4.0 * f32::EPSILON * n as f32;
            let span = (reach.ceil() as i32).clamp(1, n);
            // Match reaction_axis in reactions.wgsl. A tie at half a box goes forward.
            let cells = if periodic {
                c - span.min((n - 1) / 2)..=c + span.min(n / 2)
            } else {
                (c - span).max(0)..=(c + span).min(n - 1)
            };
            cells.map(move |x| {
                (if x < 0 {
                    x + n
                } else if x >= n {
                    x - n
                } else {
                    x
                }) as usize
            })
        };
        let [xs, ys, zs] = [0, 1, 2].map(axis);
        for z in zs {
            for y in ys.clone() {
                let base = (z * self.cells[1] as usize + y) * self.cells[0] as usize;
                for x in xs.clone() {
                    let Some(cell) = self.cell_slot(base + x) else {
                        continue;
                    };
                    let start = self.cell_starts[cell] as usize;
                    let end = self.cell_ends[cell] as usize;
                    if start < end && visit(start..end).is_break() {
                        return;
                    }
                }
            }
        }
    }
}
