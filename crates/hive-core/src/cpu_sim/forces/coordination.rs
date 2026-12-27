//! Energy-conserving variant of the simplified coordination potential.
//! E = 1/2 sum_i sum_j V_ij(r_ij, z_i), with z_i = sum_j w(r_ij).
//! Every distance affects both local counts, including distances between
//! species with no direct attraction. Evaluate dE/dz once per particle.

use super::*;
use crate::gpu_types::PAIR_COORDINATION;
use crate::potentials::coordination_order;

impl CpuSimulation {
    pub(super) fn update_coordination_response(&mut self) {
        let s = &self.effective_config.simulation;
        let is_3d = s.three_dimensions;
        let pbc = s.boundary == BoundaryMode::Periodic;
        let size = s.size.as_array(is_3d);
        let inv = self.grid.inv_box();
        let n = self.species_gpu.len();
        let particles = &self.particles;
        self.force_scratch.resize(particles.len(), [0.0; 4]);
        self.force_scratch
            .par_iter_mut()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, out)| {
                let p = particles[i];
                let a = p.type_id() as usize;
                let pos = Vec3::from_slice(&p.pos_radius);
                let z = self.aux[i].unwrapped_local[3];
                let mut dedz = 0.0;
                if a < n && self.pair_cache.has_tersoff[a] {
                    self.grid
                        .for_each_neighbor(i, is_3d, pbc, VisitOrder::Full, |j| {
                            let q = &particles[j];
                            let b = q.type_id() as usize;
                            if i == j || b >= n {
                                return ControlFlow::Continue(());
                            }
                            let entry = &self.pair_table[a * n + b];
                            if entry.meta[0] & PAIR_TERSOFF_SIMPLE == 0 {
                                return ControlFlow::Continue(());
                            }
                            let other = Vec3::from_slice(&q.pos_radius);
                            let r2 = min_image_vec(
                                pos,
                                other,
                                size,
                                inv,
                                is_3d,
                                pbc,
                                s.compensated_drift,
                            )
                            .length_squared();
                            if r2 >= 1e-10 {
                                let r = r2.sqrt();
                                let [beta, power, center, width] = entry.tersoff_b;
                                let weight = tersoff_cutoff(r, center, width).0;
                                if weight > 0.0 {
                                    let db = coordination_order(z, beta, power).1;
                                    let [_, big_b, _, lambda2] = entry.tersoff_a;
                                    dedz -= 0.5 * weight * big_b * (-lambda2 * r).exp() * db;
                                }
                            }
                            ControlFlow::Continue(())
                        });
                }
                out[0] = dedz;
            });
        // The fourth metadata lane follows its atom through sorting, checkpoint
        // restore and rejected volume moves, also for instantaneous stress.
        for (p, gradient) in self.particles.iter_mut().zip(&self.force_scratch) {
            p.meta[3] = gradient[0].to_bits();
        }
    }
}

/// Both the force pass and the pressure tensor must see the same radial force.
#[inline(always)]
pub(super) fn pair(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    b_i: f32,
    max_force: f32,
    [p, q]: [&ParticleGpu; 2],
    aux_j: &AuxParticleGpu,
) -> (f32, f32) {
    if cache.flags & PAIR_COORDINATION == 0 {
        let environment = if cache.flags & PAIR_SUTTON_CHEN == 0 {
            b_i
        } else {
            metal::slope(p) + metal::slope(q)
        };
        return eval_pairwise_entry_cached(entry, cache, r, environment, max_force);
    }
    let order = if cache.flags & PAIR_TERSOFF_SIMPLE != 0 {
        let [beta, n, _, _] = entry.tersoff_b;
        let b_j = coordination_order(aux_j.unwrapped_local[3], beta, n).0;
        0.5 * (b_i + b_j)
    } else {
        0.0
    };
    let (energy, radial) = eval_pairwise_entry_cached(entry, cache, r, order, max_force);
    let dw = tersoff_cutoff(r, entry.bond_params[2], entry.bond_params[3]).1;
    let response = -(f32::from_bits(p.meta[3]) + f32::from_bits(q.meta[3])) * dw;
    (energy, radial + response.clamp(-max_force, max_force))
}
