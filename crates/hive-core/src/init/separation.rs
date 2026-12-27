//! Strict, deterministic rejection sampling for random initial positions.
//! Cell widths are at least the largest requested separation, so opposite
//! faces and narrow periodic boxes need only the adjacent cells.
use std::collections::HashMap;

use anyhow::{bail, ensure, Result};
use rand_chacha::ChaCha8Rng;

use crate::gpu_flags::{PAIR_LENNARD_JONES, PAIR_MIE, PAIR_SUTTON_CHEN, PAIR_WCA};
use crate::{BoundaryMode, SimulationConfig};

const MAX_ATTEMPTS: usize = 2048;
type Point = [f32; 3];

pub(super) struct Placement {
    sites: HashMap<[i32; 3], Vec<(Point, usize)>>,
    species: usize,
    minimum: Vec<f64>,
    scale: f32,
    cells: [i32; 3],
    size: Point,
    axes: usize,
    periodic: bool,
}

impl Placement {
    pub(super) fn new(cfg: &SimulationConfig, size: Point) -> Result<Option<Self>> {
        let Some(scale) = cfg.simulation.initial_core_scale else {
            return Ok(None);
        };
        let species = cfg.species_count();
        let mut minimum = Vec::with_capacity(species * species);
        let mut largest = 0.0_f64;
        for (i, p) in cfg.try_to_gpu_pair_table()?.iter().enumerate() {
            let mut sigma = 0.0_f32;
            for (flag, diameter) in [
                (PAIR_LENNARD_JONES, p.lj_wca[0]),
                (PAIR_WCA, p.lj_wca[2]),
                (PAIR_MIE, p.mie_gauss[0]),
                // The nearest neighbors in an fcc crystal with lattice constant `a`.
                (
                    PAIR_SUTTON_CHEN,
                    p.tersoff_a[1] * std::f32::consts::FRAC_1_SQRT_2,
                ),
            ] {
                if p.meta[0] & flag != 0 {
                    sigma = sigma.max(diameter);
                }
            }
            let diameter = if sigma > 0.0 {
                f64::from(sigma)
            } else {
                f64::from(cfg.particles[i / species].def.radius)
                    + f64::from(cfg.particles[i % species].def.radius)
            };
            let distance = f64::from(scale) * diameter;
            ensure!(
                distance.is_finite() && distance > 0.0,
                "initialCoreScale needs a positive core diameter or nonzero radii for {}-{}",
                cfg.particles[i / species].name,
                cfg.particles[i % species].name
            );
            minimum.push(distance);
            largest = largest.max(distance);
        }
        let axes = if cfg.simulation.three_dimensions {
            3
        } else {
            2
        };
        let mut cells = [1; 3];
        for k in 0..axes {
            cells[k] = (f64::from(size[k]) / largest).floor().clamp(1., 1_000_000.) as i32;
        }
        Ok(Some(Self {
            sites: HashMap::new(),
            species,
            minimum,
            scale,
            cells,
            size,
            axes,
            periodic: cfg.simulation.boundary == BoundaryMode::Periodic,
        }))
    }

    fn key(&self, p: Point) -> [i32; 3] {
        let mut cell = [0; 3];
        for k in 0..self.axes {
            let x = f64::from(p[k]) * f64::from(self.cells[k]) / f64::from(self.size[k]);
            cell[k] = (x.floor() as i32).clamp(0, self.cells[k] - 1);
        }
        cell
    }

    fn too_close(&self, p: Point, q: Point, a: usize, b: usize) -> bool {
        let mut distance_sq = 0.0;
        for k in 0..self.axes {
            let mut dx = (f64::from(p[k]) - f64::from(q[k])).abs();
            if self.periodic {
                dx = dx.min(f64::from(self.size[k]) - dx);
            }
            distance_sq += dx * dx;
        }
        distance_sq < self.minimum[a * self.species + b].powi(2)
    }

    fn blocked(&self, p: Point, kind: usize, cell: [i32; 3]) -> bool {
        // Each neighboring cell is visited once even on a one- or two-cell axis.
        let span = |k: usize| {
            if !self.periodic {
                (-1).max(-cell[k])..=1.min(self.cells[k] - 1 - cell[k])
            } else if self.cells[k] < 3 {
                0..=self.cells[k] - 1
            } else {
                -1..=1
            }
        };
        for dz in span(2) {
            for dy in span(1) {
                for dx in span(0) {
                    let key =
                        [0, 1, 2].map(|k| (cell[k] + [dx, dy, dz][k]).rem_euclid(self.cells[k]));
                    if self.sites.get(&key).is_some_and(|sites| {
                        sites.iter().any(|&(q, b)| self.too_close(p, q, kind, b))
                    }) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(super) fn place(
        &mut self,
        index: usize,
        kind: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<Point> {
        let mut margins = [0.0; 3];
        if !self.periodic {
            let r = (0.5 * self.minimum[kind * self.species + kind]) as f32;
            for (k, width) in margins.iter_mut().enumerate().take(self.axes) {
                *width = r.min(self.size[k] * 0.25);
            }
        }
        for _ in 0..MAX_ATTEMPTS {
            let p = super::sample_random_position(rng, margins, self.size, self.axes == 3);
            let cell = self.key(p);
            if !self.blocked(p, kind, cell) {
                self.sites.entry(cell).or_default().push((p, kind));
                return Ok(p);
            }
        }
        bail!("could not place particle {index} with initialCoreScale={} after {MAX_ATTEMPTS} trials. Increase the box, reduce the scale or provide a lattice", self.scale)
    }
}
