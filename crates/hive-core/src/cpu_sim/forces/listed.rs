//! Pair forces from the stored neighbor list, added up in exact arithmetic.

use std::sync::atomic::{AtomicUsize, Ordering};

use glam::Vec4;

use super::lj::{self, shifted_four};
use super::*;
use crate::cpu_sim::exact::FixedPoint;
use crate::cpu_sim::neighbor_list::{species_of, transpose, ListPart, NeighborList, BLOCK};
use crate::potentials::metal_density;

/// Units of an electron density. This is far below the rounding of a density in single precision,
/// also for an atom that has hardly left the range of its last neighbor.
const DENSITY_UNITS: f64 = (1u64 << 32) as f64;
/// Largest density from one neighbor. For `m = 6` it is reached at `r = 0.06 a`, where the force is
/// capped. The sums have room for 128 such neighbors.
const DENSITY_CAP: f32 = (1u32 << 24) as f32;

/// Force and energy sums of one worker. Which parts a worker takes depends on timing. That has no
/// effect on the total, because integers are added.
#[derive(Default)]
pub(in crate::cpu_sim) struct ExactScratch {
    sums: Vec<[i64; 4]>,
    /// Whether a block may hold values other than zero.
    used: Vec<bool>,
    virial: i128,
}

impl ExactScratch {
    /// Zeroes what the last evaluation left behind.
    fn reset(&mut self, n: usize) {
        if self.sums.len() == n {
            for (block, used) in self.sums.chunks_mut(BLOCK).zip(&mut self.used) {
                if std::mem::take(used) {
                    block.fill([0; 4]);
                }
            }
        } else {
            self.sums.clear();
            self.sums.resize(n, [0; 4]);
            self.used.clear();
            self.used.resize(n.div_ceil(BLOCK), false);
        }
        self.virial = 0;
    }
}

#[inline(always)]
fn add(sum: &mut [i64; 4], [x, y, z, e]: [i64; 4]) {
    *sum = [
        sum[0].wrapping_add(x),
        sum[1].wrapping_add(y),
        sum[2].wrapping_add(z),
        sum[3].wrapping_add(e),
    ];
}

#[inline(always)]
fn react(sum: &mut [i64; 4], [fx, fy, fz, energy]: [i64; 4]) {
    add(sum, [-fx, -fy, -fz, energy]);
}

struct Kernel<'a> {
    sites: &'a [Vec4],
    units: FixedPoint,
    table: &'a [PairInteractionGpu],
    cache: &'a CpuPairCache,
    /// Embedding slopes in a metal, otherwise empty.
    slopes: &'a [f32],
    params: ForceEvalParams,
}

impl Kernel<'_> {
    fn part(&self, part: &ListPart, vectorize: bool, out: &mut ExactScratch) {
        for &block in &part.blocks {
            out.used[block as usize] = true;
        }
        let mut first = 0;
        for (i, &end) in part.members.clone().zip(&part.ends) {
            let partners = &part.items[first..end as usize];
            first = end as usize;
            if partners.is_empty() {
                continue;
            }
            let mut own = [0i64; 4];
            let mut virial = 0i64;
            if vectorize {
                // The list is padded to whole groups.
                for group in partners.as_chunks::<4>().0 {
                    let (terms, w) = self.shifted_lj_group(i, group, &mut out.sums);
                    add(&mut own, terms);
                    virial = virial.wrapping_add(w);
                }
            } else {
                self.pairs(i, partners, &mut own, &mut virial, &mut out.sums);
            }
            add(&mut out.sums[i], own);
            out.virial += i128::from(virial);
        }
    }

    fn pairs(
        &self,
        i: usize,
        partners: &[u32],
        own: &mut [i64; 4],
        virial: &mut i64,
        sums: &mut [[i64; 4]],
    ) {
        let p = &self.params;
        let here = self.sites[i];
        let row = species_of(here) * p.n_species;
        for &j in partners {
            let j = j as usize;
            let there = self.sites[j];
            let dr = min_image_vec(
                here.truncate(),
                there.truncate(),
                p.box_arr,
                p.inv_box,
                p.is_3d,
                p.is_pbc,
                p.compensated,
            );
            let r2 = dr.length_squared();
            let idx = row + species_of(there);
            let cache = &self.cache.entries[idx];
            if !(1e-10..=cache.max_r_cut_sq).contains(&r2) {
                continue;
            }
            let environment = if p.metal {
                self.slopes[i] + self.slopes[j]
            } else {
                0.0
            };
            let (force, energy, w) = pair_terms(&self.table[idx], cache, dr, r2, environment, p);
            let terms = self
                .units
                .quantize(force.extend(self.units.scale(0.5 * energy)));
            add(own, terms);
            react(&mut sums[j], terms);
            let w = self.units.quantize(Vec4::splat(self.units.scale(w)))[0];
            *virial = virial.wrapping_add(w);
        }
    }

    /// Four partners at once in a fluid of one species with force-shifted Lennard-Jones pairs.
    /// Returns the terms of particle `i` and the virial.
    #[inline(always)]
    fn shifted_lj_group(
        &self,
        i: usize,
        partners: &[u32; 4],
        sums: &mut [[i64; 4]],
    ) -> ([i64; 4], i64) {
        let (entry, cache, p) = (&self.table[0], &self.cache.entries[0], &self.params);
        let here = self.sites[i];
        let [a, b, c, d] = *partners;
        let site = |j: u32| self.sites[j as usize];
        let [x, y, z, _] = transpose(&[site(a), site(b), site(c), site(d)]);
        let dx = self.delta(here.x, x, 0);
        let dy = self.delta(here.y, y, 1);
        let dz = if p.is_3d {
            self.delta(here.z, z, 2)
        } else {
            Vec4::ZERO
        };
        let r2 = dx * dx + dy * dy + dz * dz;
        let active = r2.cmpge(lj::COINCIDENT_SQ) & r2.cmple(Vec4::splat(cache.max_r_cut_sq));
        let r = Vec4::select(active, r2, Vec4::ONE).sqrt();
        let active = active & r.cmplt(Vec4::splat(entry.harm_gauss[2]));
        let (energy, force) = shifted_four(r, entry, cache);
        let cap = Vec4::splat(p.max_force);
        // About a quarter of the listed pairs is out of range. Adding their zeros costs less than
        // a branch that the processor cannot predict.
        let force = Vec4::select(active, force.clamp(-cap, cap), Vec4::ZERO);
        let energy = Vec4::select(active, energy * 0.5, Vec4::ZERO);
        let along = force / r;
        // Convert whole vectors and take them apart as integers. Transposing the floating-point
        // forces instead makes the compiler reload them across the vectors it has just stored.
        let fx = self.units.quantize(dx * along);
        let fy = self.units.quantize(dy * along);
        let fz = self.units.quantize(dz * along);
        let e = self.units.quantize(self.units.scale_four(energy));
        for (k, j) in [(0, a), (1, b), (2, c), (3, d)] {
            react(&mut sums[j as usize], [fx[k], fy[k], fz[k], e[k]]);
        }
        let sum = |q: [i64; 4]| (q[0] + q[1]) + (q[2] + q[3]);
        let virial = self.units.quantize(self.units.scale_four(r * force));
        ([sum(fx), sum(fy), sum(fz), sum(e)], sum(virial))
    }

    /// The same operations as `min_image_vec` on one axis.
    #[inline(always)]
    fn delta(&self, x: f32, other: Vec4, axis: usize) -> Vec4 {
        let p = &self.params;
        if p.compensated {
            return lj::delta(x, other, *p, axis);
        }
        let d = Vec4::splat(x) - other;
        if p.is_pbc {
            d - (d * p.inv_box[axis]).round() * p.box_arr[axis]
        } else {
            d
        }
    }
}

/// Force on the first particle, energy and virial of one pair within its cutoff.
#[inline(always)]
fn pair_terms(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    dr: Vec3,
    r2: f32,
    environment: f32,
    params: &ForceEvalParams,
) -> (Vec3, f32, f32) {
    if cache.r2_only {
        if let Some((v, f_over_r)) = eval_pairwise_r2_fast(entry, cache, r2, params.max_force) {
            return (dr * f_over_r, v, r2 * f_over_r);
        }
    }
    let r = r2.sqrt();
    if params.compensated {
        if let Some((force, v)) = pair::morse_core(entry, dr, r, params.max_force) {
            return (force, v, dr.dot(force));
        }
    }
    let (v, f) = eval_pairwise_entry_cached(entry, cache, r, environment, params.max_force);
    (dr * (f / r), v, r * f)
}

/// Zeroes the workspaces for `n` particles and lets the threads take one part after another.
fn share_parts(
    list: &NeighborList,
    n: usize,
    workers: &mut Vec<ExactScratch>,
    work: impl Fn(&ListPart, &mut ExactScratch) + Sync,
) {
    let count = rayon::current_num_threads().clamp(1, list.parts.len().max(1));
    workers.resize_with(count, ExactScratch::default);
    let next = AtomicUsize::new(0);
    workers.par_iter_mut().with_max_len(1).for_each(|worker| {
        worker.reset(n);
        while let Some(part) = list.parts.get(next.fetch_add(1, Ordering::Relaxed)) {
            work(part, worker);
        }
    });
}

/// Adds the densities that the pairs of one part give to each other.
fn add_densities(
    part: &ListPart,
    sites: &[Vec4],
    (table, cache): (&[PairInteractionGpu], &CpuPairCache),
    p: &ForceEvalParams,
    out: &mut ExactScratch,
) {
    for &block in &part.blocks {
        out.used[block as usize] = true;
    }
    let mut first = 0;
    for (i, &end) in part.members.clone().zip(&part.ends) {
        let here = sites[i];
        let row = species_of(here) * p.n_species;
        let mut own = 0i64;
        for &j in &part.items[first..end as usize] {
            let there = sites[j as usize];
            let dr = min_image_vec(
                here.truncate(),
                there.truncate(),
                p.box_arr,
                p.inv_box,
                p.is_3d,
                p.is_pbc,
                p.compensated,
            );
            let r2 = dr.length_squared();
            let idx = row + species_of(there);
            let range = &cache.entries[idx];
            if range.flags & PAIR_SUTTON_CHEN == 0 || !(1e-10..=range.max_r_cut_sq).contains(&r2) {
                continue;
            }
            let density = metal_density(&table[idx], r2.sqrt()).min(DENSITY_CAP);
            let units = (f64::from(density) * DENSITY_UNITS) as i64;
            own = own.wrapping_add(units);
            let sum = &mut out.sums[j as usize][0];
            *sum = sum.wrapping_add(units);
        }
        out.sums[i][0] = out.sums[i][0].wrapping_add(own);
        first = end as usize;
    }
}

/// First pass over a metal: finds the embedding slope of every atom from its exact density.
pub(super) fn embed(
    list: &mut NeighborList,
    particles: &mut [ParticleGpu],
    workers: &mut Vec<ExactScratch>,
    tables: (&[PairInteractionGpu], &CpuPairCache),
    params: ForceEvalParams,
) {
    let n = particles.len();
    share_parts(list, n, workers, |part, worker| {
        add_densities(part, &list.sites, tables, &params, worker);
    });
    let workers = &*workers;
    list.slopes.resize(n, 0.0);
    particles
        .par_chunks_mut(BLOCK)
        .zip(list.slopes.par_chunks_mut(BLOCK))
        .with_min_len(4)
        .enumerate()
        .for_each(|(block, (particles, slopes))| {
            let mut sums = [0i64; BLOCK];
            for worker in workers.iter().filter(|worker| worker.used[block]) {
                for (sum, terms) in sums.iter_mut().zip(&worker.sums[block * BLOCK..]) {
                    *sum = sum.wrapping_add(terms[0]);
                }
            }
            for ((p, slope), sum) in particles.iter_mut().zip(slopes).zip(sums) {
                let density = sum as f64 / DENSITY_UNITS;
                metal::store_slope(p, density, tables.0, params.n_species);
                *slope = metal::slope(p);
            }
        });
}

/// Evaluates every pair of `list` and stores the forces and energies in `particles`. Returns the
/// virial.
pub(super) fn evaluate(
    list: &NeighborList,
    particles: &mut [ParticleGpu],
    workers: &mut Vec<ExactScratch>,
    species: &[SpeciesGpu],
    (table, cache): (&[PairInteractionGpu], &CpuPairCache),
    params: ForceEvalParams,
) -> f64 {
    let n = particles.len();
    let kernel = Kernel {
        sites: &list.sites,
        units: list.units,
        table,
        cache,
        slopes: &list.slopes,
        // The sum of all pairs is still capped at `maxForce` below.
        params: ForceEvalParams {
            max_force: list.force_cap(),
            ..params
        },
    };
    let vectorize = table.len() == 1
        && table[0].meta[3] == 0
        && table[0].meta[0] == crate::gpu_types::PAIR_LENNARD_JONES
        && table[0].harm_gauss[2] > 0.0;
    share_parts(list, n, workers, |part, worker| {
        kernel.part(part, vectorize, worker);
    });

    let workers = &*workers;
    particles
        .par_chunks_mut(BLOCK)
        .with_min_len(4)
        .enumerate()
        .for_each(|(block, particles)| {
            let mut sums = [[0i64; 4]; BLOCK];
            for worker in workers.iter().filter(|worker| worker.used[block]) {
                for (sum, &terms) in sums.iter_mut().zip(&worker.sums[block * BLOCK..]) {
                    add(sum, terms);
                }
            }
            for (p, sum) in particles.iter_mut().zip(sums) {
                let near = Vec4::from_array(kernel.units.restore(sum));
                let start = params.seed(p) + near;
                let (mut force, mut energy) = (start.truncate(), start.w);
                let pos = Vec3::from_slice(&p.pos_radius);
                if let Some(sp) = species.get(p.meta[0] as usize) {
                    let vel = Vec3::from_slice(&p.vel_inv_mass);
                    let (v, f) = eval_individual_forces(sp, pos, vel, params.is_3d);
                    energy += v;
                    force += f;
                }
                if params.metal {
                    energy += metal::energy(p, table, params.n_species);
                }
                let (f, energy) = params.finalize_force(pos, force, energy);
                p.force_pot = [f.x, f.y, f.z, energy];
            }
        });
    kernel
        .units
        .restore_virial(workers.iter().map(|worker| worker.virial).sum())
}

/// `Σ r⊗f` over all pairs as `[xx, yy, zz, xy, xz, yz]`. `slopes` has the embedding slopes of a
/// metal in storage order.
pub(super) fn stress(
    list: &NeighborList,
    slopes: &[f32],
    (table, cache): (&[PairInteractionGpu], &CpuPairCache),
    params: ForceEvalParams,
) -> [f64; 6] {
    let units = list.units;
    let params = ForceEvalParams {
        max_force: list.force_cap(),
        ..params
    };
    let part_sum = |part: &ListPart| {
        let mut sum = [0i128; 6];
        let mut first = 0;
        for (i, &end) in part.members.clone().zip(&part.ends) {
            let here = list.sites[i];
            let row = species_of(here) * params.n_species;
            for &j in &part.items[first..end as usize] {
                let there = list.sites[j as usize];
                let dr = min_image_vec(
                    here.truncate(),
                    there.truncate(),
                    params.box_arr,
                    params.inv_box,
                    params.is_3d,
                    params.is_pbc,
                    params.compensated,
                );
                let r2 = dr.length_squared();
                let idx = row + species_of(there);
                let entry = &cache.entries[idx];
                if !(1e-10..=entry.max_r_cut_sq).contains(&r2) {
                    continue;
                }
                let environment = if params.metal {
                    slopes[i] + slopes[j as usize]
                } else {
                    0.0
                };
                let (f, _, _) = pair_terms(&table[idx], entry, dr, r2, environment, &params);
                let scaled = [
                    [dr.x * f.x, dr.y * f.y, dr.z * f.z, 0.0],
                    [dr.x * f.y, dr.x * f.z, dr.y * f.z, 0.0],
                ];
                let [d, s] = scaled.map(|v| units.quantize(units.scale_four(v.into())));
                for (total, term) in sum.iter_mut().zip([d[0], d[1], d[2], s[0], s[1], s[2]]) {
                    *total += i128::from(term);
                }
            }
            first = end as usize;
        }
        sum
    };
    let add = |a: [i128; 6], b: [i128; 6]| std::array::from_fn(|k| a[k] + b[k]);
    list.parts
        .par_iter()
        .map(part_sum)
        .reduce(|| [0; 6], add)
        .map(|sum| units.restore_virial(sum))
}
