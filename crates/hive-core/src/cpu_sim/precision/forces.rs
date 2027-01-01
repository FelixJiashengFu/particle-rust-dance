//! One ordered row per particle. Both partners see the same radial evaluation,
//! with opposite directions and half the energy and virial. No atomic sums.
use super::radial::{wca, Pair};
use super::search::{Geometry, Search};
use super::sums::{total, Sum};
use super::{FarField, Precision};
use crate::cpu_sim::parallel::for_each_pair_mut;
use crate::gpu_flags::{
    INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, PAIR_LENNARD_JONES, PAIR_SUTTON_CHEN,
};
use crate::{BoundaryMode, ParticleF64, PressureTensor, SimulationConfig, SpeciesGpu};
use glam::DVec3;
use rayon::prelude::*;

#[derive(Default, Copy, Clone)]
pub(super) struct Resultant {
    force: DVec3,
    energy: f64,
    virial: f64,
}

pub(super) fn capped(v: DVec3, cap: f64) -> DVec3 {
    if !v.is_finite() {
        return DVec3::ZERO;
    }
    if v.abs().max_element() <= 0.5 * cap {
        return v;
    }
    v.clamp_length_max(cap)
}

fn external(
    p: &ParticleF64,
    sp: &SpeciesGpu,
    cfg: &SimulationConfig,
    geom: Geometry,
    cap: f64,
) -> (DVec3, f64) {
    let flags = sp.convert_meta[1] as u32;
    let v = |a: [f32; 4]| DVec3::new(a[0].into(), a[1].into(), a[2].into());
    let mut force = DVec3::ZERO;
    if flags & INDIV_GRAVITY != 0 {
        force += v(sp.gravity_vec) * f64::from(sp.phys[1]);
    }
    if flags & INDIV_ELECTRIC != 0 {
        let charge = if sp.phys[3].abs() > 1e-6 {
            sp.phys[3]
        } else {
            1.0
        };
        force += v(sp.electric_vec) * f64::from(charge);
    }
    let mut energy = -force.dot(p.position);
    if flags & INDIV_HARMONIC_TRAP != 0 {
        let mut d = p.position - v(sp.trap_params);
        if geom.axes == 2 {
            d.z = 0.0;
        }
        let k = f64::from(sp.trap_params[3]);
        force -= k * d;
        energy += 0.5 * k * d.length_squared();
    }
    if geom.axes == 2 {
        force.z = 0.0;
    }
    if geom.boundary == BoundaryMode::SoftWall {
        let s = &cfg.simulation;
        let wall = |r: f64| {
            wca(
                r.max(-0.09) + 0.1,
                s.wall_sigma.into(),
                s.wall_epsilon.into(),
            )
        };
        for k in 0..geom.axes {
            let (lo, push) = wall(p.position[k]);
            let (hi, pull) = wall(geom.edges[k] - p.position[k]);
            energy += lo + hi;
            force[k] += push.clamp(-cap, cap) - pull.clamp(-cap, cap);
        }
    }
    (force, energy)
}

struct Rows<'a> {
    particles: &'a [ParticleF64],
    search: &'a Search,
    pairs: &'a [Pair],
    species: usize,
    geom: Geometry,
    cap: f64,
    interacting: bool,
}

impl Rows<'_> {
    #[inline]
    fn visit(&self, i: usize, mut take: impl FnMut(usize, &Pair, DVec3, f64)) {
        if !self.interacting {
            return;
        }
        let p = &self.particles[i];
        let base = p.kind as usize * self.species;
        self.search.visit(i, self.particles.len(), |j| {
            let q = &self.particles[j];
            let pair = &self.pairs[base + q.kind as usize];
            let d = self.geom.difference(p.position, q.position);
            let r2 = d.length_squared();
            if r2 >= 1e-10 && r2 <= pair.cutoff * pair.cutoff {
                take(j, pair, d, r2.sqrt());
            }
        });
    }

    fn embedding(&self, i: usize) -> (f64, f64) {
        let index = self.particles[i].kind as usize * (self.species + 1);
        let site = &self.pairs[index].entry;
        if site.meta[0] & PAIR_SUTTON_CHEN == 0 {
            return (0., 0.);
        }
        let mut density = Sum::new();
        self.visit(i, |_, pair, _, r| {
            if pair.entry.meta[0] & PAIR_SUTTON_CHEN != 0 {
                density.add([pair.density(r)]);
            }
        });
        let root = density.finish()[0].sqrt();
        if root == 0.0 {
            return (0., 0.);
        }
        let strength = f64::from(site.tersoff_b[0]);
        (-0.5 * strength / root, -strength * root)
    }

    #[inline]
    fn evaluate(&self, i: usize, slopes: &[f64], mut add: impl FnMut(DVec3, DVec3, f64, f64)) {
        if self.species == 1
            && self.pairs[0].entry.meta[0] == PAIR_LENNARD_JONES
            && self.pairs[0].entry.meta[3] == 0
        {
            let p = self.particles[i].position;
            let pair = &self.pairs[0];
            let cutoff = pair.cutoff * pair.cutoff;
            self.search.visit(i, self.particles.len(), |j| {
                let d = self.geom.difference(p, self.particles[j].position);
                let r2 = d.length_squared();
                if r2 >= 1e-10 && r2 <= cutoff {
                    let r = r2.sqrt();
                    let (energy, f) = pair.lennard_jones(r);
                    let f = f.clamp(-self.cap, self.cap);
                    add(d, d * (f / r), energy * 0.5, r * f * 0.5);
                }
            });
            return;
        }
        self.visit(i, |j, pair, d, r| {
            let slope = if slopes.is_empty() {
                0.0
            } else {
                slopes[i] + slopes[j]
            };
            let (energy, f) = pair.evaluate(r, self.cap, slope);
            add(d, d * (f / r), energy * 0.5, r * f * 0.5);
        });
    }
}

impl Precision {
    fn prepare(&mut self, species: usize, cap: f64) -> Rows<'_> {
        if self.interacting {
            self.search
                .update(&self.state.particles, self.geom, &self.pairs, species);
        }
        Rows {
            particles: &self.state.particles,
            search: &self.search,
            pairs: &self.pairs,
            geom: self.geom,
            species,
            cap,
            interacting: self.interacting,
        }
    }

    /// Recreate only derived data. A saved force may include a brush impulse.
    pub(in crate::cpu_sim) fn restore_search(&mut self, species: usize) {
        let metal = self.metal;
        let rows = self.prepare(species, 0.0);
        if metal {
            self.slopes = (0..rows.particles.len())
                .into_par_iter()
                .map(|i| rows.embedding(i).0)
                .collect();
        }
    }

    pub(super) fn compute(
        &mut self,
        cfg: &SimulationConfig,
        species: &[SpeciesGpu],
        far: Option<&mut FarField>,
    ) {
        let n = self.state.particles.len();
        let geom = self.geom;
        let cap = f64::from(cfg.simulation.max_force.max(1e-3));
        let seeded = far.is_some();
        let far_virial = far.map_or(0., |field| {
            field.seed(
                &mut self.state.particles,
                cfg.simulation.size.as_array(geom.axes == 3),
            )
        });
        self.scratch.resize(n, Resultant::default());
        let mut results = std::mem::take(&mut self.scratch);
        let mut slopes = std::mem::take(&mut self.slopes);
        let metal = self.metal;
        let rows = self.prepare(species.len(), cap);
        if metal {
            slopes.resize(n, 0.);
            slopes
                .par_iter_mut()
                .zip(&mut results)
                .with_min_len(32)
                .enumerate()
                .for_each(|(i, (slope, out))| {
                    (*slope, out.energy) = rows.embedding(i);
                });
        }
        results
            .par_iter_mut()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, out)| {
                let p = &rows.particles[i];
                let sp = &species[p.kind as usize];
                let (f, e) = external(p, sp, cfg, geom, cap);
                let mut sum = Sum::new();
                sum.add([f.x, f.y, f.z, e, 0.]);
                if seeded {
                    sum.add([p.force.x, p.force.y, p.force.z, p.potential_energy, 0.]);
                }
                if metal {
                    sum.add([0., 0., 0., out.energy, 0.]);
                }
                rows.evaluate(i, &slopes, |_, f, e, w| sum.add([f.x, f.y, f.z, e, w]));
                let [x, y, z, energy, virial] = sum.finish();
                out.force = capped(DVec3::new(x, y, z), cap);
                out.energy = energy;
                out.virial = virial;
            });
        self.state.virial = total(&results, &|p| [p.virial])[0] + far_virial;
        for_each_pair_mut(&mut self.state.particles, &mut results, 1024, |(p, out)| {
            p.force = out.force;
            p.potential_energy = out.energy;
        });
        self.slopes = slopes;
        self.scratch = results;
    }

    pub(in crate::cpu_sim) fn tensor(
        &self,
        cfg: &SimulationConfig,
        far: Option<&FarField>,
    ) -> PressureTensor {
        let s = &cfg.simulation;
        let rows = Rows {
            particles: &self.state.particles,
            search: &self.search,
            pairs: &self.pairs,
            geom: self.geom,
            species: cfg.particles.len(),
            cap: f64::from(s.max_force.max(1e-3)),
            interacting: self.interacting,
        };
        let edges = s.size.as_array(s.three_dimensions);
        let mut sum = Sum::new();
        if let Some(far) = far {
            sum.add(far.stress(&self.state.particles, edges));
        }
        for (i, p) in self.state.particles.iter().enumerate() {
            let [x, y, z] = p.velocity.to_array();
            sum.add([x * x, y * y, z * z, x * y, x * z, y * z].map(|v| v * p.mass));
            rows.evaluate(i, &self.slopes, |d, f, _, _| {
                sum.add(
                    [
                        d.x * f.x,
                        d.y * f.y,
                        d.z * f.z,
                        d.x * f.y,
                        d.x * f.z,
                        d.y * f.z,
                    ]
                    .map(|v| v * 0.5),
                );
            });
        }
        let volume = s.size.volume_f64(s.three_dimensions);
        PressureTensor(sum.finish().map(|v| v / volume))
    }
}
