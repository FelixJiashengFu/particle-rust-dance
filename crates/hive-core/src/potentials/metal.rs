//! Sutton-Chen form of the Finnis-Sinclair potential for metals.
//!
//! ```text
//! E = sum_i [ 1/2 sum_j V_ij(r_ij) - c_i eps_ii sqrt(rho_i) ],   rho_i = sum_j phi_ij(r_ij)
//! V_ij(r) = S(r) eps_ij (a_ij/r)^n_ij,                           phi_ij(r) = S(r) (a_ij/r)^m_ij
//! ```
//!
//! The square root makes a bond weaker the more neighbors its two atoms have, which no sum over
//! pairs can do. `S` is the quintic switch of the radial potentials. It multiplies the repulsion
//! and the density, so that the force is the exact gradient inside the window as well.
//!
//! M. W. Finnis and J. E. Sinclair, Philos. Mag. A 50, 45 (1984), doi:10.1080/01418618408244210.
//! A. P. Sutton and J. Chen, Philos. Mag. Lett. 61, 139 (1990), doi:10.1080/09500839008206493.

use crate::gpu_types::PairInteractionGpu;

use super::dispatch::switch_real;
use super::scalar::Real;

/// Exponents up to this one can be multiplied out if they are whole or half numbers.
const MULTIPLIED_POWER_MAX: f32 = 32.0;

/// `x^p`. The published exponents are whole numbers, and the mean of two of them is a multiple of
/// one half. Multiplication is then faster than a logarithm and rounds less.
#[inline(always)]
fn power<R: Real>(x: R, p: R) -> R {
    let two_p = R::TWO * p;
    let halves = two_p.to_u32_trunc();
    if R::from_u32(halves) != two_p || p > R::from_f32(MULTIPLIED_POWER_MAX) {
        return x.powf(p);
    }
    let mut result = if halves & 1 == 1 { x.sqrt() } else { R::ONE };
    let mut square = x;
    let mut rest = halves >> 1;
    while rest > 0 {
        if rest & 1 == 1 {
            result *= square;
        }
        square *= square;
        rest >>= 1;
    }
    result
}

/// `a/r` with the short-distance guards of the Lennard-Jones kernel.
#[inline(always)]
fn ratio<R: Real>(a: R, r: R) -> R {
    (a / r.max(R::R_SAFE_MIN)).min(R::SIGMA_RATIO_MAX)
}

/// `(V, -dV/dr, phi, -dphi/dr)` before switching.
#[inline(always)]
pub(super) fn metal_terms_real<R: Real>(entry: &PairInteractionGpu, r: R) -> [R; 4] {
    let [epsilon, a, n, m] = entry.tersoff_a.map(R::from_f32);
    let x = ratio(a, r);
    let inv_r = R::ONE / r.max(R::R_SAFE_MIN);
    let v = epsilon * power(x, n);
    let density = power(x, m);
    [v, n * v * inv_r, density, m * density * inv_r]
}

/// What one neighbor at distance `r` adds to the density of an atom.
#[inline(always)]
pub(crate) fn metal_density_real<R: Real>(entry: &PairInteractionGpu, r: R) -> R {
    let [_, _, on, off] = entry.sw_angle.map(R::from_f32);
    if r >= off {
        return R::ZERO;
    }
    let [_, a, _, m] = entry.tersoff_a.map(R::from_f32);
    let density = power(ratio(a, r), m);
    if r > on {
        density * switch_real(r, on, off).0
    } else {
        density
    }
}

/// What one neighbor at distance `r` adds to the density of an atom.
#[inline(always)]
pub(crate) fn metal_density(entry: &PairInteractionGpu, r: f32) -> f32 {
    metal_density_real(entry, r)
}

/// `dF/drho` of the embedding energy `F = -strength sqrt(rho)`, with `strength = c eps`. The slope
/// grows without limit as the density vanishes. An atom without neighbors has no bond that could
/// use it and gets zero.
#[inline]
pub(crate) fn embedding_slope_real<R: Real>(strength: R, density: f64) -> R {
    if density > 0.0 && density.is_finite() {
        R::from_f64(-0.5 * strength.to_f64() / density.sqrt())
    } else {
        R::ZERO
    }
}

#[inline]
pub(crate) fn embedding_slope(strength: f32, density: f64) -> f32 {
    embedding_slope_real(strength, density)
}

/// `F(rho)`, recovered from the slope that travels with the atom: `F = strength^2 / (2 F')`.
#[inline]
pub(crate) fn embedding_energy_real<R: Real>(strength: R, slope: R) -> R {
    if slope < R::ZERO {
        R::HALF * strength * (strength / slope)
    } else {
        R::ZERO
    }
}

#[inline]
pub(crate) fn embedding_energy(strength: f32, slope: f32) -> f32 {
    embedding_energy_real(strength, slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_half_and_other_powers_agree_with_double_precision() {
        for p in [1.0f32, 6.0, 6.5, 9.0, 12.0, 14.0, 10.5, 7.3, 0.25, 20.0] {
            for x in [0.31f32, 0.707, 1.0, 1.413, 3.9] {
                let exact = f64::from(x).powf(f64::from(p));
                let error = (f64::from(power(x, p)) / exact - 1.0).abs();
                assert!(error < 1.5e-6, "{x}^{p}: relative error {error}");
            }
        }
    }

    #[test]
    fn the_slope_carries_the_embedding_energy() {
        for density in [1e-6f64, 0.3, 115.6, 4e5] {
            let slope = embedding_slope(39.432, density);
            let energy = f64::from(embedding_energy(39.432, slope));
            let exact = -39.432 * density.sqrt();
            assert!((energy / exact - 1.0).abs() < 3e-7, "{energy} and {exact}");
        }
        for empty in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(embedding_slope(39.432, empty), 0.0);
        }
        assert_eq!(embedding_energy(39.432, 0.0), 0.0);
    }
}
