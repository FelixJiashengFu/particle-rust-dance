#![forbid(unsafe_code)]

use std::ops::ControlFlow;

use glam::{Vec3, Vec4};
use rayon::prelude::*;

use crate::config::{BoundaryMode, MAX_SPECIES_COUNT};
use crate::gpu_types::{
    sw_triplet_index, AuxParticleGpu, PairInteractionGpu, ParticleGpu, SpeciesGpu, SwTripletGpu,
    PAIR_STILLINGER_WEBER, PAIR_SUTTON_CHEN, PAIR_TERSOFF_SIMPLE,
};
use crate::potentials::{
    eval_individual_forces, eval_pairwise_entry_cached, eval_pairwise_r2_fast,
    eval_soft_wall_forces, stillinger_weber_three_body_precomputed, tersoff_b_ij, tersoff_cutoff,
    CachedPairInvariants, SwPrecomputedPair,
};

mod angular;
mod coordination;
mod far_field;
mod listed;
mod lj;
mod metal;
mod morse;
mod pair;
mod scatter;
mod stress;
use angular::{accumulate_sw_triplets, record_sw_neighbor, SwNeighbor};
pub(super) use far_field::FarField;
pub(super) use listed::ExactScratch;
use pair::{eval_pair_interaction, PairAccum, PairSample};
pub(super) use scatter::ForceChunkScratch;

use super::ordered_sum::fill_and_sum;
use super::spatial_grid::{min_image_vec, SpatialGrid, VisitOrder};
use super::{clamp_vec3_finite, CpuSimulation};

/// CPU-only cached pair invariants and per-species Tersoff flags synchronized with `pair_table`.
pub(super) struct CpuPairCache {
    entries: Vec<CachedPairInvariants>,
    has_tersoff: Vec<bool>,
    plain_morse: bool,
}

impl CpuPairCache {
    pub(super) fn from_pair_table(pair_table: &[PairInteractionGpu], n_species: usize) -> Self {
        let entries: Vec<CachedPairInvariants> = pair_table
            .iter()
            .map(CachedPairInvariants::from_entry)
            .collect();
        let mut has_tersoff = vec![false; n_species];
        for (type_i, has_flag) in has_tersoff.iter_mut().enumerate() {
            let row_start = type_i * n_species;
            let row_end = (row_start + n_species).min(entries.len());
            if row_start < row_end {
                *has_flag = entries[row_start..row_end]
                    .iter()
                    .any(|c| (c.flags & PAIR_TERSOFF_SIMPLE) != 0);
            }
        }
        Self {
            entries,
            has_tersoff,
            plain_morse: morse::eligible(pair_table),
        }
    }
}

#[inline]
fn precompute_tersoff_b_row(
    pair_cache: &CpuPairCache,
    pair_table: &[PairInteractionGpu],
    type_i: usize,
    n_species: usize,
    lc_i: f32,
) -> Option<[f32; MAX_SPECIES_COUNT]> {
    if !pair_cache.has_tersoff.get(type_i).copied().unwrap_or(false) {
        return None;
    }
    let mut row = [1.0f32; MAX_SPECIES_COUNT];
    let row_start = type_i * n_species;
    let limit = n_species.min(MAX_SPECIES_COUNT);
    for (type_j, slot) in row.iter_mut().enumerate().take(limit) {
        let pair_idx = row_start + type_j;
        if let Some(entry) = pair_table.get(pair_idx) {
            if (entry.meta[0] & PAIR_TERSOFF_SIMPLE) != 0 {
                let [beta, n, _, _] = entry.tersoff_b;
                *slot = if entry.meta[0] & crate::gpu_types::PAIR_COORDINATION != 0 {
                    crate::potentials::coordination_order(lc_i, beta, n).0
                } else {
                    tersoff_b_ij(lc_i, beta, n)
                };
            }
        }
    }
    Some(row)
}

#[derive(Copy, Clone)]
struct ForceEvalParams {
    is_3d: bool,
    is_pbc: bool,
    compensated: bool,
    is_soft_wall: bool,
    box_arr: [f32; 3],
    inv_box: [f32; 3],
    max_force: f32,
    wall_sigma: f32,
    wall_epsilon: f32,
    n_species: usize,
    /// Some pair is a metal and needs the embedding slopes of its atoms.
    metal: bool,
    /// Whether `force_pot` holds the far part of the electrostatics when the pair loop begins.
    seeded: bool,
}

impl ForceEvalParams {
    /// Force and energy from which the sums over the pairs of `p` start.
    #[inline(always)]
    fn seed(self, p: &ParticleGpu) -> Vec4 {
        if self.seeded {
            Vec4::from_array(p.force_pot)
        } else {
            Vec4::ZERO
        }
    }

    /// `a - b` for the nearest periodic image.
    #[inline(always)]
    fn separation(self, a: Vec3, b: Vec3) -> Vec3 {
        min_image_vec(
            a,
            b,
            self.box_arr,
            self.inv_box,
            self.is_3d,
            self.is_pbc,
            self.compensated,
        )
    }

    #[inline]
    fn finalize_force(self, pos_i: Vec3, mut net_force: Vec3, mut pe_i: f32) -> (Vec3, f32) {
        if self.is_soft_wall {
            let (wall_pe, wall_force) = eval_soft_wall_forces(
                pos_i,
                self.box_arr,
                self.is_3d,
                self.wall_sigma,
                self.wall_epsilon,
                self.max_force,
            );
            net_force += wall_force;
            pe_i += wall_pe;
        }

        if !self.is_3d {
            net_force.z = 0.0;
        }
        net_force = clamp_vec3_finite(net_force, self.max_force);
        let pe_safe = if pe_i.is_finite() { pe_i } else { 0.0 };
        (net_force, pe_safe)
    }
}

#[derive(Copy, Clone)]
struct ForceBuffers<'a> {
    particles: &'a [ParticleGpu],
    aux: &'a [AuxParticleGpu],
    species_gpu: &'a [SpeciesGpu],
    pair_table: &'a [PairInteractionGpu],
    grid: &'a SpatialGrid,
    pair_cache: &'a CpuPairCache,
    sw_triplets: &'a [SwTripletGpu],
}

/// Symmetric interactions evaluate each pair once, scattering its opposite
/// force into the chunk workspace. Directional Tersoff pairs use a full shell.
/// Angular forces need both arms around each apex even in the symmetric case.
#[inline]
fn eval_particle_forces<const HALF: bool, const SW: bool>(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    scratch: Option<&mut ForceChunkScratch>,
) -> (Vec3, Vec3, f32, f32) {
    let p_i = &bufs.particles[i];
    let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
    let vel_i = Vec3::new(
        p_i.vel_inv_mass[0],
        p_i.vel_inv_mass[1],
        p_i.vel_inv_mass[2],
    );
    let type_i = p_i.meta[0] as usize;
    let lc_i = bufs.aux[i].unwrapped_local[3];

    let mut acc = PairAccum {
        net_force: Vec3::ZERO,
        pe: 0.0f32,
        virial: 0.0f32,
        scratch,
        row: precompute_tersoff_b_row(
            bufs.pair_cache,
            bufs.pair_table,
            type_i,
            params.n_species,
            lc_i,
        ),
    };

    if let Some(sp) = bufs.species_gpu.get(type_i) {
        let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, params.is_3d);
        acc.pe += pe_ind;
        acc.net_force += f_ind;
    }
    if params.metal {
        acc.pe += metal::energy(p_i, bufs.pair_table, params.n_species);
    }

    if HALF && !SW && type_i < params.n_species {
        if lj::eligible(bufs) {
            lj::accumulate(i, pos_i, bufs, params, &mut acc);
            return (pos_i, acc.net_force, acc.pe, acc.virial);
        }
        if bufs.pair_cache.plain_morse {
            morse::accumulate(i, pos_i, bufs, params, &mut acc);
            return (pos_i, acc.net_force, acc.pe, acc.virial);
        }
    }
    let order = if HALF && !SW {
        VisitOrder::Half(i)
    } else {
        VisitOrder::Full
    };
    bufs.grid
        .for_each_neighbor(i, params.is_3d, params.is_pbc, order, |j| {
            if i == j {
                return ControlFlow::Continue(());
            }
            let p_j = &bufs.particles[j];
            let type_j = p_j.meta[0] as usize;
            if type_i >= params.n_species || type_j >= params.n_species {
                return ControlFlow::Continue(());
            }
            let idx = type_i * params.n_species + type_j;
            let cache = &bufs.pair_cache.entries[idx];
            let evaluate = !HALF || j > i;
            let collect = SW && cache.flags & PAIR_STILLINGER_WEBER != 0;
            if cache.flags == 0 || (!evaluate && !collect) {
                return ControlFlow::Continue(());
            }
            let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
            let dr = params.separation(pos_i, pos_j);
            let r2 = dr.length_squared();
            if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                return ControlFlow::Continue(());
            }
            eval_pair_interaction::<HALF, SW>(
                PairSample {
                    i,
                    j,
                    type_j,
                    idx,
                    dr,
                    r2,
                },
                evaluate,
                collect,
                bufs,
                params,
                &mut acc,
            );
            ControlFlow::Continue(())
        });
    if SW {
        accumulate_sw_triplets(
            acc.scratch.expect("angular workspace"),
            bufs,
            type_i,
            params.n_species,
            &mut acc.net_force,
            &mut acc.pe,
            &mut acc.virial,
        );
    }
    (pos_i, acc.net_force, acc.pe, acc.virial)
}

impl CpuSimulation {
    /// With no interparticle potentials only external fields and walls remain.
    /// The grid is still built for reactions and to preserve particle order.
    fn compute_external_only(&mut self, params: ForceEvalParams) -> f32 {
        let species = &self.species_gpu;
        super::parallel::for_each_mut(&mut self.particles, 1024, |p| {
            let pos = Vec3::from_slice(&p.pos_radius);
            let vel = Vec3::from_slice(&p.vel_inv_mass);
            let (energy, force) = species
                .get(p.meta[0] as usize)
                .map_or((0.0, Vec3::ZERO), |sp| {
                    eval_individual_forces(sp, pos, vel, params.is_3d)
                });
            let (f, pe) = params.finalize_force(pos, force, energy);
            p.force_pot = [f.x, f.y, f.z, pe];
        });
        0.0
    }

    pub(super) fn compute_local_counts(&mut self) {
        let cfg = &self.effective_config;
        if !cfg.requires_local_count() {
            return;
        }
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let cutoff_r = cfg.simulation.cutoff_r;
        let cutoff_d = cfg.simulation.cutoff_d;
        let d = cutoff_d.max(1e-5);
        let lower = cutoff_r - d;
        let upper = cutoff_r + d;
        let lower_sq = if lower > 0.0 {
            (lower * lower).next_down()
        } else {
            0.0
        };
        let upper_sq = if upper > 0.0 {
            (upper * upper).next_up()
        } else {
            0.0
        };
        let particles = &self.particles;
        let grid = &self.grid;
        let inv_box = grid.inv_box();

        self.aux[..particles.len()]
            .par_iter_mut()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, a)| {
                let pos_i = Vec3::new(
                    particles[i].pos_radius[0],
                    particles[i].pos_radius[1],
                    particles[i].pos_radius[2],
                );
                let mut lc = 0.0f32;
                grid.for_each_neighbor(i, is_3d, is_pbc, VisitOrder::Full, |j| {
                    if j == i {
                        return ControlFlow::Continue(());
                    }
                    let p_j = &particles[j];
                    let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
                    let dr = min_image_vec(
                        pos_i,
                        pos_j,
                        box_arr,
                        inv_box,
                        is_3d,
                        is_pbc,
                        cfg.simulation.compensated_drift,
                    );
                    let r2 = dr.length_squared();
                    if r2 >= 1e-10 && r2 <= upper_sq {
                        lc += if lower > 0.0 && r2 <= lower_sq {
                            1.0
                        } else {
                            tersoff_cutoff(r2.sqrt(), cutoff_r, cutoff_d).0
                        };
                    }
                    ControlFlow::Continue(())
                });
                a.unwrapped_local[3] = lc;
            });
    }

    fn force_params(&self) -> ForceEvalParams {
        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        ForceEvalParams {
            is_3d,
            is_pbc: cfg.simulation.boundary == BoundaryMode::Periodic,
            compensated: cfg.simulation.compensated_drift,
            is_soft_wall: cfg.simulation.boundary == BoundaryMode::SoftWall,
            box_arr: cfg.simulation.size.as_array(is_3d),
            inv_box: self.grid.inv_box(),
            max_force: cfg.simulation.max_force.max(1e-3),
            wall_sigma: cfg.simulation.wall_sigma,
            wall_epsilon: cfg.simulation.wall_epsilon,
            n_species: self.species_gpu.len(),
            metal: cfg.has_sutton_chen(),
            seeded: self.far_field.is_some(),
        }
    }

    pub(super) fn compute_all_forces(&mut self) -> f32 {
        if self.particles.is_empty() {
            return 0.0;
        }

        let params = self.force_params();
        let far_virial = match &mut self.far_field {
            Some(far) => {
                let s = &self.effective_config.simulation;
                far.seed(&mut self.particles, s.size.as_array(s.three_dimensions))
            }
            None => 0.0,
        };
        let cfg = &self.effective_config;
        if cfg.pairwise.is_empty() && cfg.three_body.is_empty() && !params.seeded {
            return self.compute_external_only(params);
        }
        if let Some(list) = &mut self.neighbors {
            if params.metal {
                listed::embed(
                    list,
                    &mut self.particles,
                    &mut self.exact_scratch,
                    (&self.pair_table, &self.pair_cache),
                    params,
                );
            }
            let near = listed::evaluate(
                list,
                &mut self.particles,
                &mut self.exact_scratch,
                &self.species_gpu,
                (&self.pair_table, &self.pair_cache),
                params,
            );
            return (near + far_virial) as f32;
        }
        let directed = cfg.requires_local_count() && !cfg.has_conservative_tersoff();
        let has_sw = cfg.has_stillinger_weber();
        if cfg.has_conservative_tersoff() {
            self.update_coordination_response();
        }
        if params.metal {
            self.update_embedding_slopes();
        }
        let near = match (directed, has_sw) {
            (true, false) => self.compute_pairwise_only_forces(params),
            (false, false) => self.compute_scattered_forces::<true, false>(params),
            (false, true) => self.compute_scattered_forces::<true, true>(params),
            (true, true) => self.compute_scattered_forces::<false, true>(params),
        };
        if params.seeded {
            (f64::from(near) + far_virial) as f32
        } else {
            near
        }
    }

    fn compute_pairwise_only_forces(&mut self, params: ForceEvalParams) -> f32 {
        let n = self.particles.len();
        if self.force_scratch.len() != n {
            self.force_scratch.resize(n, [0.0; 4]);
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            pair_cache: &self.pair_cache,
            sw_triplets: &self.sw_triplets,
            grid: &self.grid,
        };

        let total_virial = fill_and_sum(&mut self.force_scratch, &|i, force_out: &mut [f32; 4]| {
            let (pos_i, net_force, pe_i, virial_i) =
                eval_particle_forces::<false, false>(i, bufs, params, None);
            let (net_force, pe_i) = if params.seeded {
                let sum = params.seed(&bufs.particles[i]) + net_force.extend(pe_i);
                (sum.truncate(), sum.w)
            } else {
                (net_force, pe_i)
            };
            let (net_force, pe_i) = params.finalize_force(pos_i, net_force, pe_i);
            *force_out = [net_force.x, net_force.y, net_force.z, pe_i];
            if virial_i.is_finite() {
                f64::from(virial_i)
            } else {
                0.0
            }
        });

        self.particles
            .par_iter_mut()
            .zip(self.force_scratch.par_iter())
            .with_min_len(2048)
            .for_each(|(p, &force_pot)| {
                p.force_pot = force_pot;
            });

        total_virial as f32
    }
}

#[cfg(test)]
mod tests;
