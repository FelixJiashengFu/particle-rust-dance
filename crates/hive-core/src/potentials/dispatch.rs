//! Pairwise potential bitflag dispatch for cached and convenience entry evaluators.

use crate::gpu_types::{
    PairInteractionGpu, PAIR_BUCKINGHAM, PAIR_COORDINATION, PAIR_COULOMB, PAIR_GAUSSIAN,
    PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER,
    PAIR_SUTTON_CHEN, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};

use super::coulomb::coulomb_real;
use super::metal::metal_terms_real;
use super::pair_cache::PairInvariantsReal;
use super::pairwise::{
    buckingham_real, gaussian_real, harmonic_real, lennard_jones_real, mie_with_norm_real,
    morse_real, shifted_force_lj_with_cut_real, wca_real, yukawa_with_shift_real,
};
use super::scalar::Real;
use super::{
    stillinger_weber_two_body, tersoff_b_ij, tersoff_simple_with_b_ij, CachedPairInvariants,
    StillingerWeberTwoBodyParams, TersoffSimpleParams,
};

/// The quintic smooth step and its negative radial derivative. Use the
/// nearer endpoint to retain precision as the potential approaches zero.
#[inline(always)]
pub(crate) fn switch_real<R: Real>(r: R, on: R, off: R) -> (R, R) {
    let width = off - on;
    let t = ((r - on).min(off - r) / width).clamp(R::ZERO, R::HALF);
    let y = t * t * t * (R::from_f64(10.0) + t * (R::from_f64(6.0) * t - R::from_f64(15.0)));
    let s = if r - on <= off - r { R::ONE - y } else { y };
    let one_minus_t = R::ONE - t;
    let ds = R::from_f64(30.0) * t * t * one_minus_t * one_minus_t / width;
    (s, ds)
}

struct PairSum<R: Real> {
    energy: R,
    force: R,
    cap: R,
    mask: u32,
    weight: R,
    slope: R,
}

impl<R: Real> PairSum<R> {
    #[inline(always)]
    fn new(cap: R) -> Self {
        Self {
            energy: R::ZERO,
            force: R::ZERO,
            cap,
            mask: 0,
            weight: R::ONE,
            slope: R::ZERO,
        }
    }

    #[inline(always)]
    fn configure_switch(&mut self, entry: &PairInteractionGpu, r: R, flags: &mut u32) {
        let mask = entry.meta[3];
        if mask != 0 {
            let [_, _, on, off] = entry.sw_angle.map(R::from_f32);
            if r >= off {
                *flags &= !mask;
            } else if r > on {
                self.mask = mask;
                (self.weight, self.slope) = switch_real(r, on, off);
            }
        }
    }

    #[inline(always)]
    fn add(&mut self, term: u32, (v, f): (R, R)) {
        let (v, f) = if self.mask & term == 0 {
            (v, f)
        } else {
            (v * self.weight, f * self.weight + v * self.slope)
        };
        self.energy += v;
        self.force += f.clamp(-self.cap, self.cap);
    }

    /// Repulsion of a metal pair and the pull of both densities, whose slopes add up to `slopes`.
    /// The two nearly cancel at a lattice site, so that only their sum is capped.
    #[inline(always)]
    fn add_metal(&mut self, [v, f, density, thinning]: [R; 4], slopes: R) {
        let force = f + slopes * thinning;
        let (v, f) = if self.mask & PAIR_SUTTON_CHEN == 0 {
            (v, force)
        } else {
            let force = force * self.weight + (v + slopes * density) * self.slope;
            (v * self.weight, force)
        };
        self.energy += v;
        self.force += f.clamp(-self.cap, self.cap);
    }
}

/// Evaluates the LJ term (shifted-force when `harm_gauss[2] > 0`, otherwise unshifted) for `entry`.
#[inline(always)]
pub(crate) fn eval_lj_entry_real<R: Real>(
    entry: &PairInteractionGpu,
    lj_vc: R,
    lj_fc: R,
    r: R,
) -> (R, R) {
    let rc = R::from_f32(entry.harm_gauss[2]);
    let sigma = R::from_f32(entry.lj_wca[0]);
    let eps = R::from_f32(entry.lj_wca[1]);
    if rc > R::ZERO {
        shifted_force_lj_with_cut_real(r, sigma, eps, rc, lj_vc, lj_fc)
    } else {
        lennard_jones_real(r, sigma, eps)
    }
}

#[inline(always)]
fn eval_primary_radial_terms<R: Real>(
    entry: &PairInteractionGpu,
    inv: &PairInvariantsReal<R>,
    r: R,
    flags: u32,
    sum: &mut PairSum<R>,
) {
    if flags & PAIR_LENNARD_JONES != 0 {
        sum.add(
            PAIR_LENNARD_JONES,
            eval_lj_entry_real(entry, inv.lj_vc, inv.lj_fc, r),
        );
    }
    if flags & PAIR_MORSE != 0 {
        sum.add(
            PAIR_MORSE,
            morse_real(
                r,
                R::from_f32(entry.morse[0]),
                R::from_f32(entry.morse[1]),
                R::from_f32(entry.morse[2]),
            ),
        );
    }
    if flags & PAIR_YUKAWA != 0 {
        sum.add(
            PAIR_YUKAWA,
            yukawa_with_shift_real(
                r,
                R::from_f32(entry.yukawa_harm[0]),
                R::from_f32(entry.yukawa_harm[1]),
                R::from_f32(entry.yukawa_harm[2]),
                inv.yukawa_v_shift,
            ),
        );
    }
    if flags & PAIR_COULOMB != 0 {
        sum.add(
            PAIR_COULOMB,
            coulomb_real(r, inv.coulomb_lanes, inv.coulomb_shift),
        );
    }
    if flags & PAIR_WCA != 0 {
        sum.add(
            PAIR_WCA,
            wca_real(
                r,
                R::from_f32(entry.lj_wca[2]),
                R::from_f32(entry.lj_wca[3]),
            ),
        );
    }
}

#[inline(always)]
fn eval_secondary_radial_terms<R: Real>(
    entry: &PairInteractionGpu,
    inv: &PairInvariantsReal<R>,
    r: R,
    slopes: R,
    flags: u32,
    sum: &mut PairSum<R>,
) {
    if flags & PAIR_SUTTON_CHEN != 0 {
        sum.add_metal(metal_terms_real(entry, r), slopes);
    }
    if flags & PAIR_BUCKINGHAM != 0 {
        sum.add(
            PAIR_BUCKINGHAM,
            buckingham_real(
                r,
                R::from_f32(entry.buckingham[0]),
                R::from_f32(entry.buckingham[1]),
                R::from_f32(entry.buckingham[2]),
                R::from_f32(entry.buckingham[3]),
            ),
        );
    }
    if flags & PAIR_HARMONIC != 0 {
        sum.add(
            PAIR_HARMONIC,
            harmonic_real(
                r,
                R::from_f32(entry.yukawa_harm[3]),
                R::from_f32(entry.harm_gauss[0]),
                R::from_f32(entry.harm_gauss[1]),
            ),
        );
    }
    if flags & PAIR_MIE != 0 {
        sum.add(
            PAIR_MIE,
            mie_with_norm_real(
                r,
                R::from_f32(entry.mie_gauss[0]),
                R::from_f32(entry.mie_gauss[1]),
                inv.mie_n,
                inv.mie_m,
                inv.mie_c,
            ),
        );
    }
    if flags & PAIR_GAUSSIAN != 0 {
        sum.add(
            PAIR_GAUSSIAN,
            gaussian_real(
                r,
                R::from_f32(entry.gaussian[0]),
                R::from_f32(entry.gaussian[1]),
                R::from_f32(entry.gaussian[2]),
            ),
        );
    }
}

/// Evaluates all 10 shared radial potentials (LJ, Morse, Yukawa, Coulomb, WCA, Sutton-Chen,
/// Buckingham, Harmonic, Mie, Gaussian) from `entry` and precomputed `invariants`.
#[inline(always)]
fn eval_shared_radial_terms<R: Real>(
    entry: &PairInteractionGpu,
    inv: &PairInvariantsReal<R>,
    r: R,
    slopes: R,
    flags: u32,
    sum: &mut PairSum<R>,
) {
    eval_primary_radial_terms(entry, inv, r, flags, sum);
    eval_secondary_radial_terms(entry, inv, r, slopes, flags, sum);
}

/// Scalar-generic radial pair evaluator for all 10 shared radial potentials and quintic taper.
#[inline(always)]
pub(crate) fn eval_radial_entry_real<R: Real>(
    entry: &PairInteractionGpu,
    inv: &PairInvariantsReal<R>,
    r: R,
    slopes: R,
    max_force_per_pair: R,
) -> (R, R) {
    if inv.flags == 0 {
        return (R::ZERO, R::ZERO);
    }
    let mut flags = inv.flags;
    if flags == PAIR_LENNARD_JONES && entry.meta[3] == 0 {
        let (v, f) = eval_lj_entry_real(entry, inv.lj_vc, inv.lj_fc, r);
        return (v, f.clamp(-max_force_per_pair, max_force_per_pair));
    }
    let mut sum = PairSum::new(max_force_per_pair);
    sum.configure_switch(entry, r, &mut flags);
    eval_shared_radial_terms(entry, inv, r, slopes, flags, &mut sum);
    (sum.energy, sum.force)
}

/// Radial part of the pairwise potentials at fixed bond order. Conservative
/// dynamics also include the response of both neighborhoods in the force loop.
///
/// `environment` is what the pair needs to know about its surroundings: the bond order of a Tersoff
/// pair, or the sum of both embedding slopes of a metal pair, whose force is then complete. The
/// energy leaves the embedding energies out.
#[inline]
pub fn eval_pairwise_entry_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    environment: f32,
    max_force_per_pair: f32,
) -> (f32, f32) {
    if cache.flags == 0 {
        return (0.0, 0.0);
    }
    let mut flags = cache.flags;
    let mut sum = PairSum::new(max_force_per_pair);
    sum.configure_switch(entry, r, &mut flags);
    let inv = PairInvariantsReal {
        flags,
        cutoff: 0.0,
        lj_vc: cache.lj_vc,
        lj_fc: cache.lj_fc,
        yukawa_v_shift: cache.yukawa_v_shift,
        coulomb_lanes: entry.coulomb,
        coulomb_shift: cache.coulomb_shift,
        mie_n: cache.mie_n,
        mie_m: cache.mie_m,
        mie_c: cache.mie_c,
    };
    eval_shared_radial_terms(entry, &inv, r, environment, flags, &mut sum);
    if flags & PAIR_TERSOFF_SIMPLE != 0 {
        let params = TersoffSimpleParams::from_pair_entry(entry);
        let radial = if flags & PAIR_COORDINATION != 0 {
            super::pairwise::tersoff_radial::<true>(r, environment, params)
        } else {
            tersoff_simple_with_b_ij(r, environment, params)
        };
        sum.add(PAIR_TERSOFF_SIMPLE, radial);
    }
    if flags & PAIR_STILLINGER_WEBER != 0 {
        sum.add(
            PAIR_STILLINGER_WEBER,
            stillinger_weber_two_body(r, StillingerWeberTwoBodyParams::from_pair_entry(entry)),
        );
    }
    (sum.energy, sum.force)
}

/// Radial pair energy and force (including SW 2-body) at fixed coordination.
/// The complete conservative force depends on the rest of the configuration. A metal pair takes the
/// sum of both embedding slopes in place of the count.
/// Returns `(potential_energy, scalar_force)` where positive `scalar_force` is repulsive along `pos_i - pos_j`.
#[inline]
pub fn eval_pairwise_entry(
    entry: &PairInteractionGpu,
    r: f32,
    local_count: f32,
    max_force_per_pair: f32,
) -> (f32, f32) {
    if entry.meta[0] == 0 {
        return (0.0, 0.0);
    }
    let cache = CachedPairInvariants::from_entry(entry);
    let b_ij = if cache.flags & PAIR_COORDINATION != 0 && cache.flags & PAIR_TERSOFF_SIMPLE != 0 {
        super::coordination_order(local_count, entry.tersoff_b[0], entry.tersoff_b[1]).0
    } else if cache.flags & PAIR_TERSOFF_SIMPLE != 0 {
        tersoff_b_ij(local_count, entry.tersoff_b[0], entry.tersoff_b[1])
    } else if cache.flags & PAIR_SUTTON_CHEN != 0 {
        local_count
    } else {
        0.0
    };
    eval_pairwise_entry_cached(entry, &cache, r, b_ij, max_force_per_pair)
}
