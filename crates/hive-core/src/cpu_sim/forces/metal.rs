//! Densities and embedding energies of metals. The first of the two passes of a Sutton-Chen
//! potential sums up the density around every atom. The pair forces of the second pass need the
//! slope of the embedding energy at both partners.

use super::*;
use crate::potentials::{embedding_energy, embedding_slope, metal_density};

/// `c epsilon` of every species, zero for one that is not a metal.
fn strength(table: &[PairInteractionGpu], n_species: usize, species: usize) -> f32 {
    match table.get(species * (n_species + 1)) {
        Some(entry) if entry.meta[0] & PAIR_SUTTON_CHEN != 0 => entry.tersoff_b[0],
        _ => 0.0,
    }
}

/// Stores the slope for an atom with this density where the force pass finds it. The lane follows
/// the atom through sorting, checkpoints and refused volume moves.
#[inline]
pub(super) fn store_slope(
    p: &mut ParticleGpu,
    density: f64,
    table: &[PairInteractionGpu],
    n_species: usize,
) {
    let strength = strength(table, n_species, p.type_id() as usize);
    p.meta[3] = embedding_slope(strength, density).to_bits();
}

#[inline]
pub(super) fn slope(p: &ParticleGpu) -> f32 {
    f32::from_bits(p.meta[3])
}

/// Embedding energy of one atom, zero without a metal.
#[inline]
pub(super) fn energy(p: &ParticleGpu, table: &[PairInteractionGpu], n_species: usize) -> f32 {
    match strength(table, n_species, p.type_id() as usize) {
        0.0 => 0.0,
        strength => embedding_energy(strength, slope(p)),
    }
}

impl CpuSimulation {
    /// Updates the slopes from the cells. The sum over the neighbors is in double precision.
    pub(super) fn update_embedding_slopes(&mut self) {
        let params = self.force_params();
        let n = params.n_species;
        let (particles, grid) = (&self.particles, &self.grid);
        let (table, cache) = (&self.pair_table, &self.pair_cache);
        self.force_scratch.resize(particles.len(), [0.0; 4]);
        self.force_scratch
            .par_iter_mut()
            .with_min_len(64)
            .enumerate()
            .for_each(|(i, out)| {
                let p = &particles[i];
                let pos = Vec3::from_slice(&p.pos_radius);
                let row = p.type_id() as usize * n;
                let mut density = 0.0f64;
                grid.for_each_neighbor(i, params.is_3d, params.is_pbc, VisitOrder::Full, |j| {
                    let q = &particles[j];
                    let kind = q.type_id() as usize;
                    if i == j || row >= table.len() || kind >= n {
                        return ControlFlow::Continue(());
                    }
                    let (entry, range) = (&table[row + kind], &cache.entries[row + kind]);
                    if range.flags & PAIR_SUTTON_CHEN == 0 {
                        return ControlFlow::Continue(());
                    }
                    let r2 = min_image_vec(
                        pos,
                        Vec3::from_slice(&q.pos_radius),
                        params.box_arr,
                        params.inv_box,
                        params.is_3d,
                        params.is_pbc,
                        params.compensated,
                    )
                    .length_squared();
                    if (1e-10..=range.max_r_cut_sq).contains(&r2) {
                        density += f64::from(metal_density(entry, r2.sqrt()));
                    }
                    ControlFlow::Continue(())
                });
                let mut p = *p;
                store_slope(&mut p, density, table, n);
                out[0] = slope(&p);
            });
        for (p, value) in self.particles.iter_mut().zip(&self.force_scratch) {
            p.meta[3] = value[0].to_bits();
        }
    }
}
