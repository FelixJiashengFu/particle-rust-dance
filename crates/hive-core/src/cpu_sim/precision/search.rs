//! Fixed-volume double-precision search. The grid stores only positions,
//! species and indices. Sorting each retained row by index fixes the addition
//! order across rebuilds, skin widths and thread counts.
use super::radial::Pair;
use crate::{BoundaryMode, ParticleF64, SimulationConfig};
use glam::DVec3;
use rayon::prelude::*;

#[derive(Copy, Clone)]
pub(super) struct Geometry {
    pub edges: DVec3,
    pub axes: usize,
    pub boundary: BoundaryMode,
}

impl Geometry {
    pub fn new(cfg: &SimulationConfig) -> Self {
        let s = &cfg.simulation;
        let mut edges = s.size.as_array(s.three_dimensions).map(f64::from);
        if !s.three_dimensions {
            edges[2] = 1.0;
        }
        Self {
            edges: edges.into(),
            axes: if s.three_dimensions { 3 } else { 2 },
            boundary: s.boundary,
        }
    }

    #[inline(always)]
    pub fn difference(self, a: DVec3, b: DVec3) -> DVec3 {
        let d = a - b;
        if self.boundary != BoundaryMode::Periodic {
            return d;
        }
        let half = self.edges * 0.5;
        if d.abs().cmplt(half).all() {
            return d;
        }
        // The state always folds positions into the primary box. Shift the
        // coordinate at the high face first to keep the smaller term intact.
        let high = DVec3::select(d.cmpge(half), self.edges, DVec3::ZERO);
        let low = DVec3::select(d.cmple(-half), self.edges, DVec3::ZERO);
        (a - high) - (b - low)
    }
}

#[derive(Default, Clone, Copy)]
struct Point {
    position: DVec3,
    index: u32,
    kind: u32,
}

#[derive(Default)]
struct Cells {
    counts: [usize; 3],
    inverse: DVec3,
    offsets: Vec<u32>,
    points: Vec<Point>,
}

impl Cells {
    fn coordinates(&self, position: DVec3) -> [usize; 3] {
        let cell = position * self.inverse;
        std::array::from_fn(|k| (cell[k] as usize).min(self.counts[k] - 1))
    }

    fn index(&self, [x, y, z]: [usize; 3]) -> usize {
        x + self.counts[0] * (y + self.counts[1] * z)
    }

    fn build(&mut self, particles: &[ParticleF64], counts: [usize; 3], edges: DVec3) {
        self.counts = counts;
        self.inverse = DVec3::from_array(counts.map(|n| n as f64)) / edges;
        let n = counts.into_iter().product::<usize>();
        self.offsets.clear();
        self.offsets.resize(n + 1, 0);
        self.points.resize(particles.len(), Point::default());
        for p in particles {
            let cell = self.index(self.coordinates(p.position));
            self.offsets[cell] += 1;
        }
        let mut end = 0;
        for offset in &mut self.offsets {
            end += *offset;
            *offset = end;
        }
        for (i, p) in particles.iter().enumerate().rev() {
            let cell = self.index(self.coordinates(p.position));
            self.offsets[cell] -= 1;
            self.points[self.offsets[cell] as usize] = Point {
                index: i as u32,
                position: p.position,
                kind: p.kind,
            };
        }
    }

    fn visit(&self, position: DVec3, geom: Geometry, mut take: impl FnMut(&Point, DVec3)) {
        let periodic = geom.boundary == BoundaryMode::Periodic;
        let share = periodic && self.counts[..geom.axes].iter().all(|&n| n >= 5);
        let center = self.coordinates(position);
        let [xs, ys, zs] = [0, 1, 2].map(|k| {
            let (c, n) = (center[k], self.counts[k]);
            let left = if periodic { n > 2 } else { c > 0 };
            let right = if periodic { n > 1 } else { c + 1 < n };
            let start = if left && c == 0 {
                n - 1
            } else {
                c - usize::from(left)
            };
            (0..1 + usize::from(left) + usize::from(right)).map(move |i| {
                let x = start + i;
                if x >= n {
                    x - n
                } else {
                    x
                }
            })
        });
        for z in zs {
            for y in ys.clone() {
                for x in xs.clone() {
                    let cell = [x, y, z];
                    let slot = self.index(cell);
                    let range = self.offsets[slot] as usize..self.offsets[slot + 1] as usize;
                    let points = &self.points[range];
                    if share {
                        // Even the two farthest points of adjacent cells are
                        // within half a box along each axis after translation.
                        let mut here = position;
                        let mut shift = DVec3::ZERO;
                        for k in 0..geom.axes {
                            if center[k] > cell[k] + 1 {
                                here[k] -= geom.edges[k];
                            }
                            if cell[k] > center[k] + 1 {
                                shift[k] = -geom.edges[k];
                            }
                        }
                        for q in points {
                            take(q, here - (q.position + shift));
                        }
                    } else {
                        for q in points {
                            take(q, geom.difference(position, q.position));
                        }
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct Row {
    indices: Vec<u32>,
    direct: bool,
}

pub(super) struct Search {
    cells: Cells,
    counts: [usize; 3],
    anchors: Vec<DVec3>,
    rows: Vec<Row>,
    skin: f64,
    margin: f64,
    direct: bool,
    pub builds: u64,
}

impl Search {
    pub fn new(cfg: &SimulationConfig, pairs: &[Pair], geom: Geometry) -> Self {
        let radius = pairs.iter().map(|p| p.cutoff).fold(0., f64::max);
        let skin = f64::from(cfg.simulation.neighbor_skin);
        // Start from the existing grid budget. Widen cells if rounding a
        // quotient up would make them even slightly narrower than the list.
        let margin = 32.0 * f64::EPSILON * geom.edges.max_element();
        let mut counts = cfg.effective_grid_cells().map(|n| n as usize);
        for (k, count) in counts.iter_mut().enumerate().take(geom.axes) {
            let safe = (geom.edges[k] / (radius + skin + margin)) as usize;
            *count = (*count).min(safe.max(1));
        }
        let direct =
            !radius.is_finite() || (skin == 0.0 && radius > 0.0 && counts.iter().all(|&n| n <= 3));
        Self {
            cells: Cells::default(),
            counts,
            anchors: Vec::new(),
            rows: Vec::new(),
            skin,
            margin,
            direct,
            builds: 0,
        }
    }

    fn covers(&self, particles: &[ParticleF64], geom: Geometry) -> bool {
        if self.anchors.len() != particles.len() || self.skin <= self.margin {
            return false;
        }
        let limit_sq = ((self.skin - self.margin) * 0.5).powi(2);
        particles
            .par_iter()
            .zip(&self.anchors)
            .with_min_len(1024)
            .all(|(p, &anchor)| geom.difference(p.position, anchor).length_squared() <= limit_sq)
    }

    pub fn update(
        &mut self,
        particles: &[ParticleF64],
        geom: Geometry,
        pairs: &[Pair],
        species: usize,
    ) {
        if self.direct || self.covers(particles, geom) {
            return;
        }
        self.builds += 1;
        self.cells.build(particles, self.counts, geom.edges);
        if self.skin > 0.0 {
            self.anchors.clear();
            self.anchors.extend(particles.iter().map(|p| p.position));
        }
        self.rows.resize_with(particles.len(), Row::default);
        // Bound the memory of dense or pathological inputs. An overfull row
        // takes the same ordered full search as an uncut interaction.
        let limit = (16_777_216 / particles.len().max(1)).clamp(64, 2048);
        self.rows
            .par_iter_mut()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, row)| {
                row.indices.clear();
                row.direct = false;
                let p = &particles[i];
                let base = p.kind as usize * species;
                self.cells.visit(p.position, geom, |other, d| {
                    if other.index as usize == i || row.direct {
                        return;
                    }
                    let cutoff = pairs[base + other.kind as usize].cutoff;
                    if cutoff == 0.0 {
                        return;
                    }
                    let r2 = d.length_squared();
                    if r2 <= (cutoff + self.skin + self.margin).powi(2) {
                        if row.indices.len() == limit {
                            row.direct = true;
                            row.indices.clear();
                        } else {
                            row.indices.push(other.index);
                        }
                    }
                });
                row.indices.sort_unstable();
            });
    }

    #[inline]
    pub fn visit(&self, i: usize, count: usize, mut f: impl FnMut(usize)) {
        if self.direct || self.rows[i].direct {
            for j in 0..count {
                if i != j {
                    f(j);
                }
            }
        } else {
            for &j in &self.rows[i].indices {
                f(j as usize);
            }
        }
    }
}
