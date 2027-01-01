//! Verlet neighbor list with a skin.
//!
//! Every pair within its cutoff plus the skin is stored. After every drift we bound the
//! change of every pair distance before evaluating forces. This includes the usual half-skin
//! criterion (Verlet, Phys. Rev. 159, 98, 1967) but permits coherent translation.
//!
//! The particles keep their order in memory between two builds. The sums over the list are exact
//! ([`super::exact`]), and the time of a build therefore has no influence on the trajectory.

mod motion;

use std::ops::Range;

use glam::{Vec3, Vec4};
use rayon::prelude::*;

use crate::config::{BoundaryMode, SimulationConfig};
use crate::gpu_types::{AuxParticleGpu, PairInteractionGpu, ParticleGpu};
use crate::neighbor_range::NeighborRange;

use self::motion::MotionBounds;
use super::exact::FixedPoint;
use super::spatial_grid::{SpatialGrid, VisitOrder};
use super::CpuSimulation;

/// Particles per block of the force workspaces.
pub(super) const BLOCK: usize = 256;
const MAX_PARTS: usize = 256;
const MIN_PART: usize = 64;

/// The neighbors of a contiguous stretch of particles.
#[derive(Default)]
pub(super) struct ListPart {
    pub(super) members: Range<usize>,
    /// End of each member's neighbors in `items`.
    pub(super) ends: Vec<u32>,
    pub(super) items: Vec<u32>,
    /// Blocks that hold a member or a neighbor.
    pub(super) blocks: Vec<u32>,
    /// One flag for every block, kept to avoid allocations.
    used: Vec<bool>,
}

pub(super) struct NeighborList {
    range: NeighborRange,
    pub(super) units: FixedPoint,
    pub(super) parts: Vec<ListPart>,
    /// `[x, y, z, species index as bits]` of the current positions, in storage order.
    pub(super) sites: Vec<Vec4>,
    /// Embedding slopes of a metal in storage order, from the last force evaluation.
    pub(super) slopes: Vec<f32>,
    /// Positions at the last build.
    anchors: Vec<Vec3>,
    /// Box of the last build.
    built_box: [f32; 3],
    builds: u64,
}

#[inline(always)]
pub(super) fn species_of(site: Vec4) -> usize {
    site.w.to_bits() as usize
}

/// A plane has no third coordinate. A start frame may still hold one, for instance of a buckled
/// layer, and the forces ignore it.
fn site(p: &ParticleGpu, is_3d: bool) -> Vec4 {
    let [x, y, z, _] = p.pos_radius;
    let z = if is_3d { z } else { 0.0 };
    Vec4::new(x, y, z, f32::from_bits(p.meta[0]))
}

impl NeighborList {
    /// The list that `config` asks for, still empty.
    pub(super) fn for_config(
        config: &SimulationConfig,
        pair_table: &[PairInteractionGpu],
    ) -> anyhow::Result<Option<Self>> {
        Ok(
            NeighborRange::for_config(config, pair_table)?.map(|range| Self {
                units: FixedPoint::new(range.force_cap, range.range),
                range,
                parts: Vec::new(),
                sites: Vec::new(),
                slopes: Vec::new(),
                anchors: Vec::new(),
                built_box: [0.0; 3],
                builds: 0,
            }),
        )
    }

    pub(super) fn builds(&self) -> u64 {
        self.builds
    }

    /// Largest force of one potential that the integer sums have room for.
    pub(super) fn force_cap(&self) -> f32 {
        self.range.force_cap
    }

    /// Copies the current positions and tells whether the list still holds every pair in range.
    ///
    /// After a volume move the anchors follow the box. A list radius `s·(r + skin)` in the new box
    /// covers a cutoff `r` as long as relative displacements fit in what is left. The distance
    /// on a periodic box can change by at most the norm of the difference of the two wrapped
    /// displacements, even when the nearest image changes.
    pub(super) fn follow(&mut self, particles: &[ParticleGpu], config: &SimulationConfig) -> bool {
        if self.anchors.len() != particles.len() || self.sites.len() != particles.len() {
            return false;
        }
        let s = &config.simulation;
        let is_3d = s.three_dimensions;
        let edges = s.size.as_array(is_3d);
        let periodic = s.boundary == BoundaryMode::Periodic;
        let scale: [f32; 3] = std::array::from_fn(|k| {
            if self.built_box[k] > 0.0 {
                edges[k] / self.built_box[k]
            } else {
                1.0
            }
        });
        let shrink = scale[..if is_3d { 3 } else { 2 }]
            .iter()
            .fold(f32::INFINITY, |a, &b| a.min(b));
        let NeighborRange { skin, range, .. } = self.range;
        // Coordinates are rounded to the spacing of single precision near the far edge.
        let rounding = 8.0 * f32::EPSILON * edges.into_iter().fold(0.0, f32::max);
        let spare = (skin * shrink).min(shrink * (range + skin) - range);
        let limit = spare - 2.0 * rounding;
        if limit <= 0.0 {
            return false;
        }
        let (edges, scale) = (Vec3::from_array(edges), Vec3::from_array(scale));
        let inverse = Vec3::new(
            1.0 / edges.x,
            1.0 / edges.y,
            if is_3d { 1.0 / edges.z } else { 0.0 },
        );
        let displacement = |pos: Vec4, anchor: Vec3| {
            let mut d = pos.truncate() - anchor * scale;
            if periodic {
                d -= (d * inverse).round() * edges;
            }
            d
        };
        // The usual half-skin test is free of loop-carried extrema. Only pay for
        // tighter bounds on steps that would otherwise rebuild the list.
        let half_sq = (0.5 * limit).powi(2);
        let near = particles
            .par_chunks(1024)
            .zip(self.sites.par_chunks_mut(1024))
            .zip(self.anchors.par_chunks(1024))
            .map(|((particles, sites), anchors)| {
                let mut near = true;
                for ((p, current), &anchor) in particles.iter().zip(sites).zip(anchors) {
                    *current = site(p, is_3d);
                    near &= displacement(*current, anchor).length_squared() <= half_sq;
                }
                near
            })
            .reduce(|| true, |a, b| a & b);
        if near && half_sq.is_finite() {
            return true;
        }
        self.sites
            .par_chunks(1024)
            .zip(self.anchors.par_chunks(1024))
            .map(|(sites, anchors)| {
                let mut bounds = MotionBounds::default();
                for (&pos, &anchor) in sites.iter().zip(anchors) {
                    bounds.record(displacement(pos, anchor));
                }
                bounds
            })
            .reduce(MotionBounds::default, MotionBounds::merge)
            .covers(limit)
    }

    /// Sorts the particles by cell and lists all pairs anew.
    pub(super) fn build(
        &mut self,
        grid: &mut SpatialGrid,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        config: &SimulationConfig,
    ) {
        grid.rebuild(particles, aux, config);
        grid.order_cells_by_id(particles, aux);
        self.builds += 1;
        let n = particles.len();
        let s = &config.simulation;
        let is_3d = s.three_dimensions;
        self.sites.clear();
        let sites = particles.par_iter().with_min_len(2048);
        self.sites.par_extend(sites.map(|p| site(p, is_3d)));
        self.anchors.clear();
        self.anchors.par_extend(
            self.sites
                .par_iter()
                .with_min_len(4096)
                .map(|s| s.truncate()),
        );
        self.built_box = s.size.as_array(is_3d);

        let count = n.div_ceil(MIN_PART).clamp(1, MAX_PARTS);
        self.parts.resize_with(count, ListPart::default);
        let stretch = n.div_ceil(count).max(1);
        let search = Search {
            range: &self.range,
            sites: &self.sites,
            grid,
            edges: self.built_box,
            is_3d,
            periodic: s.boundary == BoundaryMode::Periodic,
        };
        self.parts
            .par_iter_mut()
            .enumerate()
            .with_max_len(1)
            .for_each(|(k, part)| {
                part.members = (k * stretch).min(n)..((k + 1) * stretch).min(n);
                search.fill(part);
            });
    }
}

impl CpuSimulation {
    /// How often the neighbor list was built, or `None` without one.
    pub fn neighbor_list_builds(&self) -> Option<u64> {
        self.neighbors.as_ref().map(|list| {
            self.precise
                .as_ref()
                .map_or_else(|| list.builds(), |e| e.builds())
        })
    }

    /// Sorts the particles into the cells of their current positions.
    pub(super) fn rebuild_grid(&mut self) {
        let (particles, aux) = (&mut self.particles, &mut self.aux);
        match &mut self.neighbors {
            Some(list) => list.build(&mut self.grid, particles, aux, &self.effective_config),
            None => self.grid.rebuild(particles, aux, &self.effective_config),
        }
    }

    /// Makes the grid and the neighbor list valid after the particles have moved.
    pub(super) fn update_grid(&mut self) {
        if let Some(list) = &mut self.neighbors {
            if list.follow(&self.particles, &self.effective_config) {
                self.grid.set_box(&self.effective_config);
                return;
            }
        }
        self.rebuild_grid();
    }
}

struct Search<'a> {
    range: &'a NeighborRange,
    sites: &'a [Vec4],
    grid: &'a SpatialGrid,
    edges: [f32; 3],
    is_3d: bool,
    periodic: bool,
}

impl Search<'_> {
    fn fill(&self, part: &mut ListPart) {
        part.ends.clear();
        part.items.clear();
        part.used.clear();
        part.used.resize(self.sites.len().div_ceil(BLOCK), false);
        for i in part.members.clone() {
            part.used[i / BLOCK] = true;
            let first = part.items.len();
            self.push_neighbors(i, &mut part.items);
            // Whole groups of four. A particle does not interact with itself.
            while !(part.items.len() - first).is_multiple_of(4) {
                part.items.push(i as u32);
            }
            for &j in &part.items[first..] {
                part.used[j as usize / BLOCK] = true;
            }
            part.ends.push(part.items.len() as u32);
        }
        part.blocks.clear();
        let blocks = part.used.iter().enumerate().filter(|(_, &used)| used);
        part.blocks.extend(blocks.map(|(block, _)| block as u32));
    }

    /// Appends the partners of `i` that come later in storage order.
    fn push_neighbors(&self, i: usize, out: &mut Vec<u32>) {
        let NeighborRange {
            species, radius_sq, ..
        } = self.range;
        let here = self.sites[i];
        let row = species_of(here) * species;
        // A species that the table does not know has no interactions.
        let Some(row) = radius_sq.get(row..row + species) else {
            return;
        };
        let widest = Vec4::splat(row.iter().copied().fold(0.0, f32::max));
        let [lx, ly, lz] = self.edges;
        let edges = [Vec4::splat(lx), Vec4::splat(ly), Vec4::splat(lz)];
        let inverse = [
            Vec4::splat(1.0 / lx),
            Vec4::splat(1.0 / ly),
            Vec4::splat(if self.is_3d { 1.0 / lz } else { 0.0 }),
        ];
        let mut keep = |j: usize, r2: f32, kind: usize| {
            if row.get(kind).is_some_and(|&limit| r2 < limit) {
                out.push(j as u32);
            }
        };
        self.grid.for_each_neighbor_range(
            i,
            self.is_3d,
            self.periodic,
            VisitOrder::Half(i),
            |range| {
                let image = self.grid.image(i, range.start);
                let (groups, rest) = self.sites[range.clone()].as_chunks::<4>();
                for (g, group) in groups.iter().enumerate() {
                    let [x, y, z, w] = transpose(group);
                    let mut r2 = Vec4::ZERO;
                    for (axis, other) in [x, y, z].into_iter().enumerate() {
                        let mut d = Vec4::splat(here[axis]) - other;
                        if let Some(shift) = image {
                            d -= Vec4::splat(shift[axis]);
                        } else if self.periodic {
                            d -= (d * inverse[axis]).round() * edges[axis];
                        }
                        r2 += d * d;
                    }
                    let mask = r2.cmplt(widest).bitmask();
                    if mask == 0 {
                        continue;
                    }
                    for lane in 0..4 {
                        if mask & (1 << lane) != 0 {
                            let kind = w[lane].to_bits() as usize;
                            keep(range.start + 4 * g + lane, r2[lane], kind);
                        }
                    }
                }
                for (k, &other) in rest.iter().enumerate() {
                    let mut d = here.truncate() - other.truncate();
                    if let Some(shift) = image {
                        d -= shift;
                    } else if self.periodic {
                        for axis in 0..3 {
                            d[axis] -= (d[axis] * inverse[axis].x).round() * self.edges[axis];
                        }
                    }
                    let j = range.end - rest.len() + k;
                    keep(j, d.length_squared(), species_of(other));
                }
                std::ops::ControlFlow::Continue(())
            },
        );
    }
}

/// Columns `x`, `y`, `z` and `w` of four sites.
#[inline(always)]
pub(super) fn transpose(group: &[Vec4; 4]) -> [Vec4; 4] {
    let columns = glam::Mat4::from_cols(group[0], group[1], group[2], group[3]).transpose();
    [
        columns.x_axis,
        columns.y_axis,
        columns.z_axis,
        columns.w_axis,
    ]
}
