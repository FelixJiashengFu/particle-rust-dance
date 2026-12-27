//! Totals and frames of the current state.
#![forbid(unsafe_code)]

use crate::gpu_types::GpuStatsOut;
use crate::state::ParticleSnapshot;

use super::{exact, CpuSimulation};

impl CpuSimulation {
    /// `[Σv², kinetic, potential]` in a form that does not depend on the storage order.
    pub(super) fn exact_totals(&self) -> [f64; 3] {
        exact::total(&self.particles, |p| {
            let [vx, vy, vz, inv_mass] = p.vel_inv_mass.map(f64::from);
            let v2 = vx * vx + vy * vy + vz * vz;
            [v2, 0.5 * v2 / inv_mass, f64::from(p.force_pot[3])]
        })
    }

    pub fn stats(&self) -> GpuStatsOut {
        if self.neighbors.is_some() {
            let [sum_v2, sum_ke, sum_pe] = self.exact_totals().map(|x| x as f32);
            return GpuStatsOut {
                sum_v2,
                sum_ke,
                sum_pe,
                sum_virial: self.last_virial,
            };
        }
        let mut sum_v2 = 0.0f64;
        let mut sum_ke = 0.0f64;
        let mut sum_pe = 0.0f64;
        for p in &self.particles {
            let vx = p.vel_inv_mass[0] as f64;
            let vy = p.vel_inv_mass[1] as f64;
            let vz = p.vel_inv_mass[2] as f64;
            let v2 = vx * vx + vy * vy + vz * vz;
            if v2.is_finite() {
                let inv_m = f64::from(p.vel_inv_mass[3]);
                let mass = 1.0 / inv_m;
                let ke = 0.5 * mass * v2;
                sum_v2 += v2;
                if ke.is_finite() {
                    sum_ke += ke;
                }
            }
            let pe = p.force_pot[3] as f64;
            if pe.is_finite() {
                sum_pe += pe;
            }
        }
        GpuStatsOut {
            sum_v2: sum_v2 as f32,
            sum_ke: sum_ke as f32,
            sum_pe: sum_pe as f32,
            sum_virial: if self.last_virial.is_finite() {
                self.last_virial
            } else {
                0.0
            },
        }
    }

    /// The current frame. With a neighbor list the particles come in the order of their persistent
    /// numbers, so that sums over a frame do not depend on when the list was built.
    pub fn snapshot(&self) -> ParticleSnapshot {
        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let box_size = cfg.simulation.size.as_array(is_3d);
        let n = self.particles.len();
        let mut positions = Vec::with_capacity(n);
        let mut velocities = Vec::with_capacity(n);
        let mut forces = Vec::with_capacity(n);
        let mut potential_energies = Vec::with_capacity(n);
        let mut unwrapped_positions = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut orig_ids = Vec::with_capacity(n);
        let mut local_counts = Vec::with_capacity(n);
        let mut cluster_ids = Vec::with_capacity(n);
        let mut any_cluster = false;

        let records = self.neighbors.as_ref().map(|_| self.ordered_records());
        let (particles, aux) = match &records {
            Some((particles, aux)) => (particles, aux),
            None => (&self.particles, &self.aux),
        };
        for (p, a) in particles.iter().zip(aux) {
            positions.push([p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]]);
            velocities.push([p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]]);
            forces.push(p.reported_force(&self.species_gpu));
            potential_energies.push(p.force_pot[3]);
            unwrapped_positions.push([
                a.unwrapped_local[0],
                a.unwrapped_local[1],
                a.unwrapped_local[2],
            ]);
            types.push(p.meta[0]);
            orig_ids.push(p.meta[1]);
            local_counts.push(a.unwrapped_local[3]);
            if p.meta[2] != u32::MAX {
                any_cluster = true;
            }
            cluster_ids.push(p.meta[2]);
        }

        ParticleSnapshot {
            positions,
            velocities,
            forces,
            potential_energies,
            unwrapped_positions,
            types,
            orig_ids,
            local_counts,
            cluster_ids: if any_cluster { Some(cluster_ids) } else { None },
            step: self.step,
            sim_time: self.sim_time,
            box_size,
            is_3d,
            boundary: cfg.simulation.boundary,
            species_names: cfg.species_names().into(),
            species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
            species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
        }
    }
}
