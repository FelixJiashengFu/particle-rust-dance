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
        if let Some(totals) = self.precision_totals() {
            return totals.portable();
        }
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
        let fields = &self.species_gpu;
        if self.neighbors.is_some() && self.precise.is_none() {
            let records = self
                .record_order()
                .into_iter()
                .map(|i| (&self.particles[i], &self.aux[i]));
            ParticleSnapshot::from_records(records, cfg, fields, self.step, self.sim_time)
        } else {
            let records = self.particles.iter().zip(&self.aux);
            ParticleSnapshot::from_records(records, cfg, fields, self.step, self.sim_time)
        }
    }
}
