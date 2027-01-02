//! Thin double-precision parameter adapter delegating all 10 shared radial potentials
//! and quintic switching to `crate::potentials`.
use crate::gpu_flags::PAIR_COULOMB;
use crate::potentials::{
    eval_lj_entry_real, eval_radial_entry_real, metal_density_real, PairInvariantsReal,
};
use crate::{PairInteractionGpu, SimulationConfig};

pub(super) struct Pair {
    pub cutoff: f64,
    pub entry: PairInteractionGpu,
    invariants: PairInvariantsReal<f64>,
}

impl Pair {
    pub(super) fn table(cfg: &SimulationConfig, entries: &[PairInteractionGpu]) -> Vec<Self> {
        let lanes = cfg
            .electrostatics
            .as_ref()
            .map(|e| e.pair_lanes(cfg.damping(e)));
        let n = cfg.particles.len();
        let q = |i: usize| f64::from(cfg.particles[i].def.charge);
        entries
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut charge = lanes.unwrap_or_default();
                if p.meta[0] & PAIR_COULOMB != 0 {
                    charge[0] *= q(i / n) * q(i % n);
                }
                Self::new(*p, charge)
            })
            .collect()
    }

    fn new(entry: PairInteractionGpu, charge: [f64; 4]) -> Self {
        let invariants = PairInvariantsReal::<f64>::from_entry_with_coulomb(&entry, charge);
        Self {
            cutoff: invariants.cutoff,
            entry,
            invariants,
        }
    }

    #[inline(always)]
    pub(super) fn lennard_jones(&self, r: f64) -> (f64, f64) {
        eval_lj_entry_real(&self.entry, self.invariants.lj_vc, self.invariants.lj_fc, r)
    }

    #[inline(always)]
    pub(super) fn density(&self, r: f64) -> f64 {
        metal_density_real(&self.entry, r)
    }

    /// Pair energy and signed radial force. The metal term includes the
    /// response of both embedding energies through their density slopes.
    #[inline(always)]
    pub(super) fn evaluate(&self, r: f64, cap: f64, slopes: f64) -> (f64, f64) {
        eval_radial_entry_real(&self.entry, &self.invariants, r, slopes, cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_flags::PAIR_LENNARD_JONES;

    #[test]
    fn force_shift_keeps_the_quadratic_energy_just_inside_the_cutoff() {
        let mut p = PairInteractionGpu::default();
        p.meta[0] = PAIR_LENNARD_JONES;
        p.lj_wca = [1., 1., 0., 0.];
        p.harm_gauss[2] = 2.5;
        let pair = Pair::new(p, [0.; 4]);
        let rc = 2.5_f64;
        let q = (1.0 / rc).powi(6);
        let curvature = 24.0 * q * (26.0 * q - 7.0) / rc.powi(2);
        for r in [rc.next_down(), rc - 1e-12, rc - 1e-9] {
            let (energy, force) = pair.lennard_jones(r);
            let dr = r - rc;
            assert!((energy / (0.5 * dr * dr * curvature) - 1.0).abs() < 1e-8);
            assert!((force / (-dr * curvature) - 1.0).abs() < 1e-8);
        }
        assert_eq!(pair.lennard_jones(rc), (0., 0.));
        assert_eq!(pair.lennard_jones(rc.next_up()), (0., 0.));
    }
}
