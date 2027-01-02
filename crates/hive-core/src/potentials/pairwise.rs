//! Pairwise interatomic potential kernels and invariant precomputation helpers.

use crate::gpu_types::PairInteractionGpu;

use super::scalar::Real;
use super::{EXP_CLAMP_MAX, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX, TERSOFF_BZ_MIN};

/// Smooth Tersoff cutoff `f_c(r)` and derivative `df_c/dr`.
#[inline]
pub fn tersoff_cutoff(r: f32, cutoff_r: f32, cutoff_d: f32) -> (f32, f32) {
    let d = cutoff_d.max(1e-5);
    let lower = cutoff_r - d;
    let upper = cutoff_r + d;
    if r <= lower {
        (1.0, 0.0)
    } else if r >= upper {
        (0.0, 0.0)
    } else {
        let arg = std::f32::consts::FRAC_PI_2 * (r - cutoff_r) / d;
        let fc = 0.5 - 0.5 * arg.sin();
        let dfc = -(std::f32::consts::FRAC_PI_4 / d) * arg.cos();
        (fc, dfc)
    }
}

/// Generic Lennard-Jones 12-6 potential: `(V(r), F(r) = -dV/dr)`.
#[inline(always)]
pub(crate) fn lennard_jones_real<R: Real>(r: R, sigma: R, epsilon: R) -> (R, R) {
    let inv_r = R::ONE / r.max(R::R_SAFE_MIN);
    let sr = (sigma * inv_r).min(R::SIGMA_RATIO_MAX);
    let sr2 = sr * sr;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    let v = R::from_f64(4.0) * epsilon * (sr12 - sr6);
    let f = R::from_f64(24.0) * epsilon * (R::TWO * sr12 - sr6) * inv_r;
    (v, f)
}

/// 1. Lennard-Jones 12-6 potential: `(V(r), F(r) = -dV/dr)`.
#[inline(always)]
pub fn lennard_jones(r: f32, sigma: f32, epsilon: f32) -> (f32, f32) {
    lennard_jones_real(r, sigma, epsilon)
}

/// `z = (rc - r) / r`. The force-shifted power at the cutoff is
/// `((1 + z)^(N + 1) - 1 - (N + 1) z) / (1 + z)`. Factor out `z^2` before
/// evaluating so rounding cannot overwhelm the remaining potential.
#[inline]
fn shifted_power<R: Real, const N: u32>(z: R) -> R {
    let mut coefficient = R::ONE;
    let mut polynomial = R::ONE;
    for k in (2..N).rev() {
        coefficient *= R::from_u32(k + 1) / R::from_u32(N - k);
        polynomial = polynomial * z + coefficient;
    }
    z * z * polynomial / (R::ONE + z)
}

/// Generic truncated, force-shifted LJ using precomputed `(vc, fc) = lennard_jones_real(rc, sigma, epsilon)`.
#[inline(always)]
pub(crate) fn shifted_force_lj_with_cut_real<R: Real>(
    r: R,
    sigma: R,
    epsilon: R,
    rc: R,
    vc: R,
    fc: R,
) -> (R, R) {
    if r >= rc {
        return (R::ZERO, R::ZERO);
    }
    if R::USE_HIGH_PRECISION_SERIES
        && rc - r < R::from_f64(1e-4) * rc
        && r >= R::R_SAFE_MIN
        && sigma < R::SIGMA_RATIO_MAX * r
    {
        let z = (rc - r) / r;
        let q = (sigma / rc).powi(6);
        let increment = |n: R| (n * z.ln_1p()).exp_m1();
        let v = R::from_f64(4.0)
            * epsilon
            * q
            * (q * shifted_power::<R, 13>(z) - shifted_power::<R, 7>(z));
        let f = R::from_f64(24.0)
            * epsilon
            * q
            * (R::TWO * q * increment(R::from_f64(13.0)) - increment(R::from_f64(7.0)))
            / rc;
        return (v, f);
    }
    let (v, f) = lennard_jones_real(r, sigma, epsilon);
    (v - vc + (r - rc) * fc, f - fc)
}

/// Truncated, force-shifted LJ. At rc both V and -dV/dr vanish.
/// Same convention as https://docs.lammps.org/pair_lj_smooth_linear.html
#[inline]
pub fn shifted_force_lj(r: f32, sigma: f32, epsilon: f32, rc: f32) -> (f32, f32) {
    if r >= rc {
        return (0.0, 0.0);
    }
    let (vc, fc) = lennard_jones(rc, sigma, epsilon);
    shifted_force_lj_with_cut(r, sigma, epsilon, rc, vc, fc)
}

/// Truncated, force-shifted LJ using precomputed `(vc, fc) = lennard_jones(rc, sigma, epsilon)`.
#[inline(always)]
pub fn shifted_force_lj_with_cut(
    r: f32,
    sigma: f32,
    epsilon: f32,
    rc: f32,
    vc: f32,
    fc: f32,
) -> (f32, f32) {
    shifted_force_lj_with_cut_real(r, sigma, epsilon, rc, vc, fc)
}

/// Generic Morse potential: `V(r) = De * ((1 - exp(-a*(r - re)))^2 - 1)`, `F(r) = -dV/dr`.
#[inline(always)]
pub(crate) fn morse_real<R: Real>(r: R, de: R, a: R, re: R) -> (R, R) {
    let exp_arg = (-a * (r - re)).clamp(R::EXP_CLAMP_MIN, R::EXP_REPULSIVE_MAX);
    let e = exp_arg.exp();
    if R::USE_HIGH_PRECISION_SERIES {
        let diff = if exp_arg.abs() < R::from_f64(1e-4) {
            exp_arg.exp_m1()
        } else {
            e - R::ONE
        };
        let v = de * e * (e - R::TWO);
        let f = R::TWO * a * de * e * diff;
        (v, f)
    } else {
        let one_minus_e = R::ONE - e;
        let v = de * (one_minus_e * one_minus_e - R::ONE);
        let f = -R::TWO * a * de * e * one_minus_e;
        (v, f)
    }
}

/// 2. Morse potential: `V(r) = De * ((1 - exp(-a*(r - re)))^2 - 1)`, `F(r) = -dV/dr`.
#[inline(always)]
pub fn morse(r: f32, de: f32, a: f32, re: f32) -> (f32, f32) {
    morse_real(r, de, a, re)
}

/// Precomputes the Tersoff bond-order factor `b_ij(local_count, beta, n)`.
#[inline]
pub fn tersoff_b_ij(local_count: f32, beta: f32, n: f32) -> f32 {
    let z = local_count.max(0.0);
    let n_safe = n.max(1e-3);
    let bz = beta.max(0.0) * z;
    let bz_n = if bz > TERSOFF_BZ_MIN {
        (n_safe * bz.ln()).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp()
    } else {
        0.0
    };
    (1.0 + bz_n).powf(-1.0 / (2.0 * n_safe))
}

/// Bond order and db/dz for the conservative model. Raising only bases <= 1
/// avoids overflow for high coordination or a sharp transition (large n).
/// The limiting slope at zero exists for the required n >= 1.
#[inline]
pub(crate) fn coordination_order(z: f32, beta: f32, n: f32) -> (f32, f32) {
    let x = beta * z;
    if x == 0.0 {
        return (1.0, if n == 1.0 { -0.5 * beta } else { 0.0 });
    }
    let (scale, power, fraction) = if x <= 1.0 {
        let p = x.powf(n);
        (1.0, p, p / (1.0 + p))
    } else {
        let p = (1.0 / x).powf(n);
        (1.0 / x.sqrt(), p, 1.0 / (1.0 + p))
    };
    let b = scale * (1.0 + power).powf(-0.5 / n);
    (b, -0.5 * b * (fraction / z))
}

/// Parameters for [`tersoff_simple`] and [`tersoff_simple_with_b_ij`].
#[derive(Copy, Clone, Debug)]
pub struct TersoffSimpleParams {
    pub big_a: f32,
    pub big_b: f32,
    pub lambda1: f32,
    pub lambda2: f32,
    pub beta: f32,
    pub n: f32,
    pub cutoff_r: f32,
    pub cutoff_d: f32,
}

impl TersoffSimpleParams {
    #[inline]
    pub fn from_pair_entry(entry: &PairInteractionGpu) -> Self {
        Self {
            big_a: entry.tersoff_a[0],
            big_b: entry.tersoff_a[1],
            lambda1: entry.tersoff_a[2],
            lambda2: entry.tersoff_a[3],
            beta: entry.tersoff_b[0],
            n: entry.tersoff_b[1],
            cutoff_r: entry.tersoff_b[2],
            cutoff_d: entry.tersoff_b[3],
        }
    }
}

/// Simplified Tersoff bond-order pair potential using a precomputed bond-order factor `b_ij`.
#[inline]
pub fn tersoff_simple_with_b_ij(r: f32, b_ij: f32, params: TersoffSimpleParams) -> (f32, f32) {
    tersoff_radial::<false>(r, b_ij, params)
}

#[inline]
pub(super) fn tersoff_radial<const CONSERVATIVE: bool>(
    r: f32,
    b_ij: f32,
    params: TersoffSimpleParams,
) -> (f32, f32) {
    let (fc, dfc) = tersoff_cutoff(r, params.cutoff_r, params.cutoff_d);
    if fc <= 0.0 && dfc == 0.0 {
        return (0.0, 0.0);
    }
    // Nonnegative decay constants in the conservative mode make the extra
    // exponent clamp unnecessary. Use the same decay in the z derivative.
    let decay = |lambda: f32| {
        let arg = -lambda * r;
        if CONSERVATIVE {
            arg.exp()
        } else {
            arg.clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX).exp()
        }
    };
    let vr = params.big_a * decay(params.lambda1);
    let dvr = -params.lambda1 * vr;
    let va = -b_ij * params.big_b * decay(params.lambda2);
    let dva = -params.lambda2 * va;

    let inner = vr + va;
    let dinner = dvr + dva;
    let v = fc * inner;
    let f = -(dfc * inner + fc * dinner);
    (v, f)
}

/// 3. Simplified Tersoff bond-order pair potential at fixed coordination `local_count`.
///
/// `V(r, z) = f_c(r) * (A exp(-lambda1 * r) - b_ij(z) * B exp(-lambda2 * r))`
/// `F(r, z) = -dV/dr|_z`.
#[inline]
pub fn tersoff_simple(r: f32, local_count: f32, params: TersoffSimpleParams) -> (f32, f32) {
    let b_ij = tersoff_b_ij(local_count, params.beta, params.n);
    tersoff_simple_with_b_ij(r, b_ij, params)
}

/// Generic Yukawa cutoff potential shift `V(cutoff)` (or `0` if `cutoff <= 0`).
#[inline]
pub(crate) fn yukawa_v_shift_real<R: Real>(strength: R, kappa: R, cutoff: R) -> R {
    if cutoff > R::ZERO {
        strength
            * (-kappa.max(R::ZERO) * cutoff)
                .clamp(R::EXP_CLAMP_MIN, R::ZERO)
                .exp()
            / cutoff
    } else {
        R::ZERO
    }
}

/// Precomputes the Yukawa cutoff potential shift `V(cutoff)` (or `0.0` if `cutoff <= 0.0`).
#[inline]
pub fn yukawa_v_shift(strength: f32, kappa: f32, cutoff: f32) -> f32 {
    yukawa_v_shift_real(strength, kappa, cutoff)
}

/// Generic screened Coulomb / Yukawa potential using precomputed `v_shift`.
#[inline(always)]
pub(crate) fn yukawa_with_shift_real<R: Real>(
    r: R,
    strength: R,
    kappa: R,
    cutoff: R,
    v_shift: R,
) -> (R, R) {
    if cutoff > R::ZERO && r >= cutoff {
        return (R::ZERO, R::ZERO);
    }
    let r_safe = r.max(R::R_SAFE_MIN);
    let k = kappa.max(R::ZERO);
    let e = (-k * r_safe).clamp(R::EXP_CLAMP_MIN, R::ZERO).exp();
    let vr = strength * e / r_safe;
    let f = vr * (R::ONE / r_safe + k);
    (vr - v_shift, f)
}

/// Screened Coulomb / Yukawa potential using a precomputed `v_shift = yukawa_v_shift(strength, kappa, cutoff)`.
#[inline(always)]
pub fn yukawa_with_shift(
    r: f32,
    strength: f32,
    kappa: f32,
    cutoff: f32,
    v_shift: f32,
) -> (f32, f32) {
    yukawa_with_shift_real(r, strength, kappa, cutoff, v_shift)
}

/// 4. Screened Coulomb / Yukawa potential: `V(r) = strength * exp(-kappa * r) / r` (shifted if `cutoff > 0`).
#[inline]
pub fn yukawa(r: f32, strength: f32, kappa: f32, cutoff: f32) -> (f32, f32) {
    if cutoff > 0.0 && r >= cutoff {
        return (0.0, 0.0);
    }
    let v_shift = yukawa_v_shift(strength, kappa, cutoff);
    yukawa_with_shift(r, strength, kappa, cutoff, v_shift)
}

/// Generic Weeks-Chandler-Andersen purely repulsive potential (`r_cut = 2^(1/6) * sigma`).
#[inline(always)]
pub(crate) fn wca_real<R: Real>(r: R, sigma: R, epsilon: R) -> (R, R) {
    let r_cut = R::TWO_POW_1_6 * sigma;
    if r >= r_cut {
        return (R::ZERO, R::ZERO);
    }
    if R::USE_HIGH_PRECISION_SERIES {
        let r_safe = r.max(R::R_SAFE_MIN);
        let q = (sigma / r_safe).min(R::SIGMA_RATIO_MAX).powi(6);
        let q_minus_half = q - R::HALF;
        (
            R::from_f64(4.0) * epsilon * q_minus_half * q_minus_half,
            R::from_f64(48.0) * epsilon * q * q_minus_half / r_safe,
        )
    } else {
        let (v_lj, f_lj) = lennard_jones_real(r, sigma, epsilon);
        (v_lj + epsilon, f_lj)
    }
}

/// 5. Weeks-Chandler-Andersen purely repulsive potential (`r_cut = 2^(1/6) * sigma`).
#[inline(always)]
pub fn wca(r: f32, sigma: f32, epsilon: f32) -> (f32, f32) {
    wca_real(r, sigma, epsilon)
}

/// Generic Buckingham exp-6 potential: `V(r) = A * exp(-B * r) - C / r^6`.
#[inline(always)]
pub(crate) fn buckingham_real<R: Real>(r: R, a: R, b: R, c: R, r_min: R) -> (R, R) {
    let r_safe = r.max(R::R_SAFE_MIN);
    if r_min > R::ZERO && r_safe < r_min {
        let e_min = (-b * r_min)
            .clamp(R::EXP_CLAMP_MIN, R::EXP_REPULSIVE_MAX)
            .exp();
        let inv6_min = R::ONE / r_min.powi(6).max(R::BUCKINGHAM_R6_MIN);
        let v_min = a * e_min - c * inv6_min;
        let f_min = a * b * e_min - R::from_f64(6.0) * c * inv6_min / r_min;
        let gap = r_min - r_safe;
        let f_floor = f_min.max(R::from_f64(10.0));
        let f_wall = f_floor + R::from_f64(500.0) * gap;
        let v_wall = v_min + f_floor * gap + R::from_f64(250.0) * gap * gap;
        return (v_wall, f_wall);
    }
    let e = (-b * r_safe)
        .clamp(R::EXP_CLAMP_MIN, R::EXP_REPULSIVE_MAX)
        .exp();
    let inv6 = R::ONE / r_safe.powi(6).max(R::BUCKINGHAM_R6_MIN);
    let v = a * e - c * inv6;
    let f = a * b * e - R::from_f64(6.0) * c * inv6 / r_safe;
    (v, f)
}

/// 6. Buckingham exp-6 potential: `V(r) = A * exp(-B * r) - C / r^6`.
#[inline(always)]
pub fn buckingham(r: f32, a: f32, b: f32, c: f32, r_min: f32) -> (f32, f32) {
    buckingham_real(r, a, b, c, r_min)
}

/// Generic harmonic spring potential: `V(r) = 0.5 * k * (r - r0)^2` inside `cutoff`.
#[inline(always)]
pub(crate) fn harmonic_real<R: Real>(r: R, k: R, r0: R, cutoff: R) -> (R, R) {
    if cutoff > R::ZERO && r >= cutoff {
        return (R::ZERO, R::ZERO);
    }
    let dr = r - r0;
    (R::HALF * k * dr * dr, -k * dr)
}

/// 7. Harmonic spring potential: `V(r) = 0.5 * k * (r - r0)^2` inside `cutoff`.
#[inline(always)]
pub fn harmonic(r: f32, k: f32, r0: f32, cutoff: f32) -> (f32, f32) {
    harmonic_real(r, k, r0, cutoff)
}

/// Generic Mie exponents `(n, m)` validation and normalization constant `C`.
#[inline]
pub(crate) fn mie_validated_norm_real<R: Real>(n: R, m: R) -> (R, R, R) {
    let (n, m) = if (n - m).abs() < R::from_f64(1e-3) || n <= R::ZERO || m <= R::ZERO {
        (R::from_f64(12.0), R::from_f64(6.0))
    } else {
        (n, m)
    };
    let c = (n / (n - m))
        * ((m / (n - m)) * (n / m).ln())
            .clamp(R::EXP_CLAMP_MIN, R::EXP_CLAMP_MAX)
            .exp();
    (n, m, c)
}

/// Precomputes validated Mie exponents `(n, m)` and normalization constant `C`.
#[inline]
pub fn mie_validated_norm(n: f32, m: f32) -> (f32, f32, f32) {
    mie_validated_norm_real(n, m)
}

/// Generic generalized Mie (n, m) potential using precomputed validated `(n, m, c)`.
#[inline(always)]
pub(crate) fn mie_with_norm_real<R: Real>(r: R, sigma: R, epsilon: R, n: R, m: R, c: R) -> (R, R) {
    let r_safe = r.max(R::R_SAFE_MIN);
    let sr = (sigma / r_safe).clamp(R::MIE_RATIO_MIN, R::SIGMA_RATIO_MAX);
    let log_sr = sr.ln();
    let sr_n = (n * log_sr).clamp(R::EXP_CLAMP_MIN, R::EXP_CLAMP_MAX).exp();
    let sr_m = (m * log_sr).clamp(R::EXP_CLAMP_MIN, R::EXP_CLAMP_MAX).exp();
    let v = c * epsilon * (sr_n - sr_m);
    let f = c * epsilon * (n * sr_n - m * sr_m) / r_safe;
    (v, f)
}

/// Generalized Mie (n, m) potential using precomputed validated `(n, m, c)` from [`mie_validated_norm`].
#[inline(always)]
pub fn mie_with_norm(r: f32, sigma: f32, epsilon: f32, n: f32, m: f32, c: f32) -> (f32, f32) {
    mie_with_norm_real(r, sigma, epsilon, n, m, c)
}

/// 8. Generalized Mie (n, m) potential: `V(r) = C * eps * ((sigma/r)^n - (sigma/r)^m)`.
#[inline]
pub fn mie(r: f32, sigma: f32, epsilon: f32, n: f32, m: f32) -> (f32, f32) {
    let (n, m, c) = mie_validated_norm(n, m);
    mie_with_norm(r, sigma, epsilon, n, m, c)
}

/// Generic Gaussian potential: `V(r) = A * exp(-(r - r0)^2 / (2 * sigma^2))`.
#[inline(always)]
pub(crate) fn gaussian_real<R: Real>(r: R, a: R, sigma: R, r0: R) -> (R, R) {
    let s2 = (sigma * sigma).max(R::from_f64(1e-8));
    let d = r - r0;
    let e = (-R::HALF * d * d / s2)
        .clamp(R::EXP_CLAMP_MIN, R::ZERO)
        .exp();
    let v = a * e;
    let f = a * (d / s2) * e;
    (v, f)
}

/// 9. Gaussian potential: `V(r) = A * exp(-(r - r0)^2 / (2 * sigma^2))`.
#[inline(always)]
pub fn gaussian(r: f32, a: f32, sigma: f32, r0: f32) -> (f32, f32) {
    gaussian_real(r, a, sigma, r0)
}
