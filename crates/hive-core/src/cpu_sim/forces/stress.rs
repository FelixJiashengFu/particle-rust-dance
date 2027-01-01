//! Pressure tensor of the current configuration, evaluated separately from the force loop.

use super::*;
use crate::cpu_sim::exact;
use crate::cpu_sim::neighbor_list::NeighborList;
use crate::cpu_sim::ordered_sum::ordered_sum;
use crate::stress::PressureTensor;

/// Diagonal `[xx, yy, zz]` and off-diagonal `[xy, xz, yz]` parts of a symmetric tensor.
#[derive(Copy, Clone, Default)]
struct Symmetric {
    diagonal: Vec3,
    shear: Vec3,
}

impl Symmetric {
    /// Adds the symmetric part of `weight · a⊗b`.
    #[inline(always)]
    fn add(&mut self, a: Vec3, b: Vec3, weight: f32) {
        self.diagonal += a * b * weight;
        self.shear += (Vec3::new(a.x, a.x, a.y) * Vec3::new(b.y, b.z, b.z)
            + Vec3::new(a.y, a.z, a.z) * Vec3::new(b.x, b.x, b.y))
            * (0.5 * weight);
    }

    fn components(self) -> [f64; 6] {
        let (d, s) = (self.diagonal, self.shear);
        [d.x, d.y, d.z, s.x, s.y, s.z].map(f64::from)
    }
}

impl CpuSimulation {
    /// Advances `passes` steps like [`Self::step`] and appends the pressure tensor after every
    /// step whose number is a multiple of `every`, before a volume move that is due there.
    pub fn step_recording_stress(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<PressureTensor>,
    ) {
        let every = u64::from(every.max(1));
        self.advance(passes, |sim| {
            if sim.step.is_multiple_of(every) {
                series.push(sim.pressure_tensor());
            }
        });
    }

    /// `sum` with the reciprocal part of an Ewald sum.
    fn with_far_stress(&self, mut sum: [f64; 6]) -> [f64; 6] {
        let s = &self.effective_config.simulation;
        if let Some(far) = &self.far_field {
            let edges = s.size.as_array(s.three_dimensions);
            for (total, part) in sum.iter_mut().zip(far.stress(&self.particles, edges)) {
                *total += part;
            }
        }
        sum
    }

    /// The tensor in exact arithmetic, so that it does not depend on the age of the list.
    fn listed_pressure_tensor(&self, list: &NeighborList, volume: f64) -> PressureTensor {
        let kinetic = exact::total(&self.particles, |p| {
            let [x, y, z, inv_mass] = p.vel_inv_mass.map(f64::from);
            [x * x, y * y, z * z, x * y, x * z, y * z].map(|v| v / inv_mass)
        });
        let tables = (self.pair_table.as_slice(), &self.pair_cache);
        let params = self.force_params();
        let slopes: Vec<f32> = if params.metal {
            self.particles.iter().map(metal::slope).collect()
        } else {
            Vec::new()
        };
        let pairs = listed::stress(list, &slopes, tables, params);
        let sum = self.with_far_stress(std::array::from_fn(|k| kinetic[k] + pairs[k]));
        PressureTensor(sum.map(|component| component / volume))
    }

    /// Instantaneous pressure tensor `(Σ m·v⊗v + Σ r⊗f)/V`.
    ///
    /// Its trace gives the scalar pressure: pair and three-body forces count, walls and external
    /// fields do not. In 2D the `z` components are zero.
    pub fn pressure_tensor(&self) -> PressureTensor {
        if let Some(engine) = &self.precise {
            return engine.tensor(&self.effective_config, self.far_field.as_ref());
        }
        let cfg = &self.effective_config;
        let s = &cfg.simulation;
        let params = self.force_params();
        let (is_3d, is_pbc, n_species) = (params.is_3d, params.is_pbc, params.n_species);
        let max_force = params.max_force;
        let directed = cfg.requires_local_count() && !cfg.has_conservative_tersoff();
        let angular = cfg.has_stillinger_weber();
        let interacting = angular || self.far_field.is_some() || !cfg.pairwise.is_empty();
        let volume = s.size.volume_f64(is_3d);
        if let Some(list) = &self.neighbors {
            return self.listed_pressure_tensor(list, volume);
        }

        let sum = ordered_sum(
            0..self.particles.len(),
            &Vec::new,
            &|neighbors: &mut Vec<SwNeighbor>, i| {
                neighbors.clear();
                let p = &self.particles[i];
                let pos = Vec3::from_slice(&p.pos_radius);
                let vel = Vec3::from_slice(&p.vel_inv_mass);
                let type_i = p.meta[0] as usize;
                let mut acc = Symmetric::default();
                acc.add(vel, vel, 1.0 / p.vel_inv_mass[3]);
                if !interacting {
                    return acc.components();
                }

                let bond_order = precompute_tersoff_b_row(
                    &self.pair_cache,
                    &self.pair_table,
                    type_i,
                    n_species,
                    self.aux[i].unwrapped_local[3],
                );
                // A legacy Tersoff pair has a different force in each direction, so every
                // pair is seen twice and counted by half. Otherwise once is enough.
                let weight = if directed { 0.5 } else { 1.0 };
                let order = if directed || angular {
                    VisitOrder::Full
                } else {
                    VisitOrder::Half(i)
                };
                self.grid.for_each_neighbor(i, is_3d, is_pbc, order, |j| {
                    let q = &self.particles[j];
                    let type_j = q.meta[0] as usize;
                    if i == j || type_i >= n_species || type_j >= n_species {
                        return ControlFlow::Continue(());
                    }
                    let idx = type_i * n_species + type_j;
                    let cache = &self.pair_cache.entries[idx];
                    let collect = angular && cache.flags & PAIR_STILLINGER_WEBER != 0;
                    let evaluate = directed || j > i;
                    if cache.flags == 0 || !(evaluate || collect) {
                        return ControlFlow::Continue(());
                    }
                    let dr = params.separation(pos, Vec3::from_slice(&q.pos_radius));
                    let r2 = dr.length_squared();
                    if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                        return ControlFlow::Continue(());
                    }
                    let (entry, r) = (&self.pair_table[idx], r2.sqrt());
                    if evaluate {
                        if s.compensated_drift {
                            if let Some((force, _)) = pair::morse_core(entry, dr, r, max_force) {
                                acc.add(dr, force, weight);
                                return ControlFlow::Continue(());
                            }
                        }
                        let b = bond_order.as_ref().map_or(0.0, |row| row[type_j]);
                        let (_, f) =
                            coordination::pair(entry, cache, r, b, max_force, [p, q], &self.aux[j]);
                        acc.add(dr, dr, weight * f / r);
                    }
                    if collect {
                        record_sw_neighbor(neighbors, j, type_j, dr, r, entry);
                    }
                    ControlFlow::Continue(())
                });
                angular::for_each_triplet(
                    neighbors,
                    &self.sw_triplets,
                    type_i,
                    n_species,
                    |a, b, f| {
                        acc.add(a.u, f.arm_a, 1.0);
                        acc.add(b.u, f.arm_b, 1.0);
                    },
                );
                acc.components()
            },
        );
        PressureTensor(self.with_far_stress(sum).map(|sum| sum / volume))
    }
}

#[cfg(test)]
mod tests;
