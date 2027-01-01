//! A direct energy reference. Hold only one site's bonds at a time, not a
//! dense matrix. No force routine, spatial hash or packed range hint is used.
use anyhow::{ensure, Result};
use glam::DVec3;

use super::{coulomb::Coulomb, radial};
use crate::gpu_flags::*;
use crate::{
    sw_triplet_index, BoundaryMode, PairInteractionGpu, ParticleSnapshot, SimulationConfig,
    SpeciesGpu, SwTripletGpu,
};

pub(super) struct Model<'a> {
    pub frame: &'a ParticleSnapshot,
    positions: Vec<DVec3>,
    pub native: Option<&'a [crate::ParticleF64]>,
    pub order: Vec<usize>,
    pub axes: usize,
    pub volume: f64,
    pub pairs: Vec<PairInteractionGpu>,
    pub species: Vec<SpeciesGpu>,
    pub coulomb: Option<Coulomb>,
    radial_support: Vec<f64>,
    triplets: Vec<SwTripletGpu>,
    coordination: Option<(f64, f64)>,
    wall: Option<(f64, f64)>,
    edges: DVec3,
    periodic: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Perturb {
    Move(usize, DVec3),
    Strain(usize, usize, f64),
}

pub(super) struct Site<'a> {
    index: usize,
    bonds: Vec<Bond<'a>>,
}

struct Bond<'a> {
    other: usize,
    vector: DVec3,
    pair: &'a PairInteractionGpu,
    affects_site: bool,
}

struct Arm {
    kind: usize,
    unit: DVec3,
    factor: f64,
}

pub(super) fn validate_particles(frame: &ParticleSnapshot, species_count: usize) -> Result<()> {
    let n = frame.positions.len();
    ensure!(
        n > 0
            && [
                frame.types.len(),
                frame.velocities.len(),
                frame.potential_energies.len(),
                frame.forces.len(),
                frame.orig_ids.len(),
            ]
            .iter()
            .all(|&len| len == n),
        "expected a non-empty frame with complete per-particle data"
    );
    ensure!(
        frame.types.iter().all(|&t| (t as usize) < species_count),
        "unknown particle type"
    );
    ensure!(
        frame
            .positions
            .iter()
            .chain(&frame.velocities)
            .chain(&frame.forces)
            .flatten()
            .chain(&frame.potential_energies)
            .all(|v| v.is_finite()),
        "frame contains non-finite values"
    );
    Ok(())
}

impl<'a> Model<'a> {
    pub fn new(
        cfg: &SimulationConfig,
        frame: &'a ParticleSnapshot,
        native: Option<&'a [crate::ParticleF64]>,
    ) -> Result<Self> {
        let s = &cfg.simulation;
        let axes = if s.three_dimensions { 3 } else { 2 };
        let species = cfg.to_gpu_species();
        ensure!(
            species.iter().all(|p| p.convert_meta[1] as u32 & (INDIV_MAGNETIC | INDIV_VORTEX) == 0 && p.magnetic_vec[3] == 0.0),
            "magnetic and vortex forces have no position-only potential. Remove those fields to check the other forces"
        );
        validate_particles(frame, species.len())?;
        // The two backends can hold identical particles in different cell
        // orders. Sum the reference in the same order on both backends.
        let mut order: Vec<_> = (0..frame.len()).collect();
        order.sort_unstable_by_key(|&i| frame.orig_ids[i]);
        ensure!(
            order
                .windows(2)
                .all(|p| frame.orig_ids[p[0]] != frame.orig_ids[p[1]]),
            "force checks need unique original IDs"
        );
        let mut edges = DVec3::from_array(frame.box_size.map(f64::from));
        if axes == 2 {
            edges.z = 1.0;
        }
        ensure!(
            edges.is_finite() && edges.min_element() > 0.0,
            "invalid live box"
        );
        ensure!(
            frame.is_3d == s.three_dimensions && frame.boundary == s.boundary,
            "frame geometry differs from the force model"
        );
        let pairs = cfg.try_to_gpu_pair_table()?;
        let positions: Vec<_> = if let Some(records) = native {
            ensure!(
                records.len() == frame.len()
                    && records
                        .iter()
                        .enumerate()
                        .all(|(i, p)| p.id == frame.orig_ids[i] && p.kind == frame.types[i]),
                "cpu-f64 records do not match the frame"
            );
            records.iter().map(|p| p.position).collect()
        } else {
            frame
                .positions
                .iter()
                .map(|&[x, y, z]| {
                    DVec3::new(x.into(), y.into(), if axes == 3 { z.into() } else { 0.0 })
                })
                .collect()
        };
        let coulomb = Coulomb::new(cfg, &frame.types, &positions, edges, axes);
        let charged = coulomb.as_ref().map_or(0.0, Coulomb::support);
        let radial_support = |p: &PairInteractionGpu| {
            let charged = if p.meta[0] & PAIR_COULOMB == 0 {
                0.0
            } else {
                charged
            };
            radial::support(p).max(charged)
        };
        Ok(Self {
            frame,
            native,
            positions,
            order,
            axes,
            volume: edges.x * edges.y * edges.z,
            radial_support: pairs.iter().map(radial_support).collect(),
            coulomb,
            pairs,
            species,
            triplets: cfg.try_to_gpu_sw_triplets()?,
            coordination: cfg
                .requires_local_count()
                .then_some((s.cutoff_r.into(), s.cutoff_d.into())),
            wall: (s.boundary == BoundaryMode::SoftWall)
                .then_some((s.wall_sigma.into(), s.wall_epsilon.into())),
            edges,
            periodic: s.boundary == BoundaryMode::Periodic,
        })
    }

    fn position(&self, index: usize) -> DVec3 {
        self.positions[index]
    }

    pub fn force(&self, id: usize) -> [f64; 3] {
        self.native.map_or_else(
            || self.frame.forces[id].map(f64::from),
            |p| p[id].force.to_array(),
        )
    }

    fn image(&self, v: DVec3) -> DVec3 {
        if self.periodic {
            v - self.edges * (v / self.edges).round()
        } else {
            v
        }
    }

    pub fn external(&self, index: usize, offset: DVec3) -> f64 {
        let sp = self.species[self.frame.types[index] as usize];
        let flags = sp.convert_meta[1] as u32;
        let pos = self.position(index) + offset;
        let vec = |a: [f32; 4]| DVec3::from_slice(&a.map(f64::from));
        let mut u = 0.0;
        if flags & INDIV_GRAVITY != 0 {
            u -= f64::from(sp.phys[1]) * vec(sp.gravity_vec).dot(pos);
        }
        if flags & INDIV_ELECTRIC != 0 {
            let q = if sp.phys[3].abs() > 1e-6 {
                sp.phys[3]
            } else {
                1.0
            };
            u -= f64::from(q) * vec(sp.electric_vec).dot(pos);
        }
        if flags & INDIV_HARMONIC_TRAP != 0 {
            let mut dr = pos - vec(sp.trap_params);
            if self.axes == 2 {
                dr.z = 0.0;
            }
            u += 0.5 * f64::from(sp.trap_params[3]) * dr.length_squared();
        }
        if let Some((sigma, eps)) = self.wall {
            for axis in 0..self.axes {
                for d in [pos[axis], self.edges[axis] - pos[axis]] {
                    u += radial::wca(d.max(-0.09) + 0.1, sigma, eps);
                }
            }
        }
        u
    }

    /// An atom can affect a neighbor's site even in the absence of a direct
    /// pair term, through the global coordination count of that neighbor.
    pub fn site(&self, index: usize, only_many_body: bool, margin: f64) -> Result<Site<'_>> {
        let center = self.position(index);
        let row = self.frame.types[index] as usize * self.species.len();
        let mut bonds = Vec::new();
        for &other in &self.order {
            if other == index {
                continue;
            }
            let kind = self.frame.types[other];
            let pair = &self.pairs[row + kind as usize];
            let flags = pair.meta[0];
            if flags == 0 && self.coordination.is_none() {
                continue;
            }
            let vector = self.image(self.position(other) - center);
            let r = vector.length();
            let mut range = self.coordination.map_or(0.0, |(c, w)| c + w.max(1e-5));
            if flags & PAIR_TERSOFF_SIMPLE != 0 {
                range = range
                    .max(f64::from(pair.tersoff_b[2]) + f64::from(pair.tersoff_b[3]).max(1e-5));
            }
            if flags & PAIR_STILLINGER_WEBER != 0 {
                range = range.max(f64::from(pair.sw_two[1]) * f64::from(pair.sw_two[2]));
            }
            if flags & PAIR_SUTTON_CHEN != 0 {
                range = range.max(f64::from(pair.sw_angle[3]));
            }
            // Still visit every other particle. Only omit a bond if it cannot
            // contribute at *any* probe position. Displacement changes its
            // length by at most h and a strain component by at most strain*r.
            let lower = r * (1.0 - super::differences::STRAIN) - margin;
            let affects_site = range > 0.0 && lower <= range;
            if !affects_site && (only_many_body || flags & !PAIR_COORDINATION == 0) {
                continue;
            }
            ensure!(r > margin && r >= 1e-5,
                "overlap or displacement too large between particle IDs {} and {} (r={r:.6e}). Separate the particles or reduce the displacement",
                self.frame.orig_ids[index], self.frame.orig_ids[other]);
            if !affects_site && lower > self.radial_support[row + kind as usize] {
                continue;
            }
            bonds.push(Bond {
                other,
                vector,
                pair,
                affects_site,
            });
        }
        Ok(Site { index, bonds })
    }
}

impl Site<'_> {
    pub fn affected_centers(&self) -> impl Iterator<Item = usize> + '_ {
        self.bonds
            .iter()
            .filter(|b| b.affects_site)
            .map(|b| b.other)
    }

    /// During a displacement the moved atom owns the full radial energy of
    /// its incident bonds. Under a strain, each endpoint owns half instead.
    pub fn energy(&self, model: &Model<'_>, perturb: Perturb) -> f64 {
        let radial_weight = match perturb {
            Perturb::Move(id, _) => {
                if id == self.index {
                    1.0
                } else {
                    0.0
                }
            }
            Perturb::Strain(..) => 0.5,
        };
        let vector = |bond: &Bond<'_>| match perturb {
            Perturb::Move(id, dx) if self.index == id => model.image(bond.vector - dx),
            Perturb::Move(id, dx) if bond.other == id => model.image(bond.vector + dx),
            Perturb::Move(..) => bond.vector,
            Perturb::Strain(a, b, eps) => {
                // Affine strain of the chosen periodic image, including the box.
                let mut v = bond.vector;
                v[a] += eps * bond.vector[b];
                v
            }
        };
        let z = model.coordination.map_or(0.0, |(center, width)| {
            self.bonds
                .iter()
                .map(|b| radial::cutoff(vector(b).length(), center, width))
                .sum()
        });
        let mut energy = 0.0;
        let mut density = 0.0;
        let mut arms = Vec::new();
        for bond in &self.bonds {
            let d = vector(bond);
            let r = d.length();
            let p = bond.pair;
            if radial_weight != 0.0 {
                energy += radial_weight * radial::energy(p, r);
                if let Some(coulomb) = &model.coulomb {
                    energy += radial_weight * coulomb.pair(self.index, bond.other, r);
                }
            }
            if p.meta[0] & PAIR_TERSOFF_SIMPLE != 0 {
                energy += radial::directed_bond(p, r, z);
            }
            if p.meta[0] & PAIR_SUTTON_CHEN != 0 {
                density += radial::metal_density(p, r);
            }
            if p.meta[0] & PAIR_STILLINGER_WEBER != 0 {
                let [_, sigma, a, _] = p.sw_two.map(f64::from);
                if r < sigma * a {
                    arms.push(Arm {
                        kind: model.frame.types[bond.other] as usize,
                        unit: d / r,
                        factor: (f64::from(p.sw_angle[0]) * sigma / (r - sigma * a)).exp(),
                    });
                }
            }
        }
        let apex = model.frame.types[self.index] as usize;
        let like = &model.pairs[apex * (model.species.len() + 1)];
        if like.meta[0] & PAIR_SUTTON_CHEN != 0 {
            energy -= f64::from(like.tersoff_b[0]) * density.sqrt();
        }
        for (i, a) in arms.iter().enumerate() {
            for b in &arms[..i] {
                let key = sw_triplet_index(apex, a.kind, b.kind, model.species.len());
                let Some(t) = model.triplets.get(key) else {
                    continue;
                };
                let [eps, lambda, cos0, active] = t.params.map(f64::from);
                if active > 0.0 {
                    let angle = a.unit.dot(b.unit) - cos0;
                    energy += eps * lambda * angle * angle * a.factor * b.factor;
                }
            }
        }
        energy
    }
}
