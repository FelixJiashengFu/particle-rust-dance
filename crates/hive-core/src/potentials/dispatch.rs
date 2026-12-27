//! Pairwise potential bitflag dispatch for cached and convenience entry evaluators.

use crate::gpu_types::{
    PairInteractionGpu, PAIR_BUCKINGHAM, PAIR_COORDINATION, PAIR_COULOMB, PAIR_GAUSSIAN,
    PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER,
    PAIR_SUTTON_CHEN, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};

use super::{
    buckingham, coulomb, gaussian, harmonic, lennard_jones, mie_with_norm, morse,
    shifted_force_lj_with_cut, stillinger_weber_two_body, tersoff_b_ij, tersoff_simple_with_b_ij,
    wca, yukawa_with_shift, CachedPairInvariants, StillingerWeberTwoBodyParams,
    TersoffSimpleParams,
};

/// The quintic smooth step and its negative radial derivative. Use the
/// nearer endpoint to retain precision as the potential approaches zero.
#[inline]
pub(super) fn switch(r: f32, on: f32, off: f32) -> (f32, f32) {
    let width = off - on;
    let t = ((r - on).min(off - r) / width).clamp(0.0, 0.5);
    let y = t * t * t * (10.0 + t * (6.0 * t - 15.0));
    let s = if r - on <= off - r { 1.0 - y } else { y };
    let ds = 30.0 * t * t * (1.0 - t) * (1.0 - t) / width;
    (s, ds)
}

struct PairSum {
    energy: f32,
    force: f32,
    cap: f32,
    mask: u32,
    weight: f32,
    slope: f32,
}

impl PairSum {
    #[inline(always)]
    fn add(&mut self, term: u32, (v, f): (f32, f32)) {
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
    fn add_metal(&mut self, [v, f, density, thinning]: [f32; 4], slopes: f32) {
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

#[inline(always)]
fn eval_primary_pairwise_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    tersoff_b_ij: f32,
    flags: u32,
    sum: &mut PairSum,
) {
    if flags & PAIR_LENNARD_JONES != 0 {
        let rc = entry.harm_gauss[2];
        let vf = if rc > 0.0 {
            shifted_force_lj_with_cut(
                r,
                entry.lj_wca[0],
                entry.lj_wca[1],
                rc,
                cache.lj_vc,
                cache.lj_fc,
            )
        } else {
            lennard_jones(r, entry.lj_wca[0], entry.lj_wca[1])
        };
        sum.add(PAIR_LENNARD_JONES, vf);
    }
    if flags & PAIR_MORSE != 0 {
        sum.add(
            PAIR_MORSE,
            morse(r, entry.morse[0], entry.morse[1], entry.morse[2]),
        );
    }
    if flags & PAIR_TERSOFF_SIMPLE != 0 {
        let params = TersoffSimpleParams::from_pair_entry(entry);
        let radial = if flags & PAIR_COORDINATION != 0 {
            super::pairwise::tersoff_radial::<true>(r, tersoff_b_ij, params)
        } else {
            tersoff_simple_with_b_ij(r, tersoff_b_ij, params)
        };
        sum.add(PAIR_TERSOFF_SIMPLE, radial);
    }
    if flags & PAIR_YUKAWA != 0 {
        sum.add(
            PAIR_YUKAWA,
            yukawa_with_shift(
                r,
                entry.yukawa_harm[0],
                entry.yukawa_harm[1],
                entry.yukawa_harm[2],
                cache.yukawa_v_shift,
            ),
        );
    }
    if flags & PAIR_COULOMB != 0 {
        sum.add(PAIR_COULOMB, coulomb(r, entry.coulomb, cache.coulomb_shift));
    }
    if flags & PAIR_WCA != 0 {
        sum.add(PAIR_WCA, wca(r, entry.lj_wca[2], entry.lj_wca[3]));
    }
}

#[inline(always)]
fn eval_secondary_pairwise_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    environment: f32,
    flags: u32,
    sum: &mut PairSum,
) {
    if flags & PAIR_SUTTON_CHEN != 0 {
        sum.add_metal(super::metal::metal_terms(entry, r), environment);
    }
    if flags & PAIR_BUCKINGHAM != 0 {
        sum.add(
            PAIR_BUCKINGHAM,
            buckingham(
                r,
                entry.buckingham[0],
                entry.buckingham[1],
                entry.buckingham[2],
                entry.buckingham[3],
            ),
        );
    }
    if flags & PAIR_HARMONIC != 0 {
        sum.add(
            PAIR_HARMONIC,
            harmonic(
                r,
                entry.yukawa_harm[3],
                entry.harm_gauss[0],
                entry.harm_gauss[1],
            ),
        );
    }
    if flags & PAIR_MIE != 0 {
        sum.add(
            PAIR_MIE,
            mie_with_norm(
                r,
                entry.mie_gauss[0],
                entry.mie_gauss[1],
                cache.mie_n,
                cache.mie_m,
                cache.mie_c,
            ),
        );
    }
    if flags & PAIR_GAUSSIAN != 0 {
        sum.add(
            PAIR_GAUSSIAN,
            gaussian(r, entry.gaussian[0], entry.gaussian[1], entry.gaussian[2]),
        );
    }
    if flags & PAIR_STILLINGER_WEBER != 0 {
        sum.add(
            PAIR_STILLINGER_WEBER,
            stillinger_weber_two_body(r, StillingerWeberTwoBodyParams::from_pair_entry(entry)),
        );
    }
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
    let mut sum = PairSum {
        energy: 0.0,
        force: 0.0,
        cap: max_force_per_pair,
        mask: 0,
        weight: 1.0,
        slope: 0.0,
    };
    let mask = entry.meta[3];
    if mask != 0 {
        let [_, _, on, off] = entry.sw_angle;
        if r >= off {
            flags &= !mask;
        } else if r > on {
            sum.mask = mask;
            (sum.weight, sum.slope) = switch(r, on, off);
        }
    }
    eval_primary_pairwise_cached(entry, cache, r, environment, flags, &mut sum);
    eval_secondary_pairwise_cached(entry, cache, r, environment, flags, &mut sum);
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
