//! Internal scalar-generic floating-point and 3D vector traits shared by f32 and f64 CPU kernels.

use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Rem, Sub, SubAssign,
};

use glam::{DVec3, Vec3};

use super::{
    BUCKINGHAM_R6_MIN, EXP_CLAMP_MAX, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX, MIE_RATIO_MIN, R_SAFE_MIN,
    SIGMA_RATIO_MAX, SOFT_WALL_CLAMP_EPS, TWO_POW_1_6,
};

/// 3D vector associated with a [`Real`] scalar (`glam::Vec3` for `f32`, `glam::DVec3` for `f64`).
pub(crate) trait Vec3Real<R: Real>:
    Copy
    + Clone
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + AddAssign
    + SubAssign
    + Mul<R, Output = Self>
    + MulAssign<R>
    + Div<R, Output = Self>
    + Neg<Output = Self>
    + Index<usize, Output = R>
    + IndexMut<usize>
{
    const ZERO: Self;
    const Z: Self;

    fn new(x: R, y: R, z: R) -> Self;
    fn from_f32_array(a: [f32; 3]) -> Self;
    fn dot(self, rhs: Self) -> R;
    fn cross(self, rhs: Self) -> Self;
    fn length_squared(self) -> R;
    fn length(self) -> R;
    fn normalize(self) -> Self;
    fn is_finite(self) -> bool;
    fn abs_max_element(self) -> R;
    fn x(self) -> R;
    fn y(self) -> R;
}

/// Scalar floating-point trait unifying f32 and f64 CPU physics kernels.
pub(crate) trait Real:
    Copy
    + Clone
    + Default
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Neg<Output = Self>
{
    type Vec3: Vec3Real<Self>;

    const ZERO: Self;
    const ONE: Self;
    const TWO: Self;
    const HALF: Self;
    const TAU: Self;
    const FRAC_2_SQRT_PI: Self;
    const TWO_POW_1_6: Self;
    const R_SAFE_MIN: Self;
    const SIGMA_RATIO_MAX: Self;
    const MIE_RATIO_MIN: Self;
    const EXP_CLAMP_MIN: Self;
    const EXP_CLAMP_MAX: Self;
    const EXP_REPULSIVE_MAX: Self;
    const SOFT_WALL_CLAMP_EPS: Self;
    const BUCKINGHAM_R6_MIN: Self;
    const INFINITY: Self;

    /// Enables high-precision near-cutoff series (shifted-force LJ, WCA cancellation-free form)
    /// in f64 while preserving bit-exact WGSL/SIMD parity for f32.
    const USE_HIGH_PRECISION_SERIES: bool;

    fn from_f32(v: f32) -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn from_u32(v: u32) -> Self;
    fn to_u32_trunc(self) -> u32;

    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, min: Self, max: Self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn powi(self, n: i32) -> Self;
    fn powf(self, p: Self) -> Self;
    fn rem_euclid(self, rhs: Self) -> Self;
    fn is_finite(self) -> bool;
    fn is_infinite(self) -> bool;

    /// Complementary error function: Abramowitz-Stegun rational approximation for f32 (GPU parity),
    /// `libm::erfc` for f64.
    fn erfc(self) -> Self;

    /// First Box-Muller uniform variate in `(0, 1)` from a PCG hash output.
    fn box_muller_u1(hash: u32) -> Self;

    /// Second Box-Muller uniform variate in `[0, 1)` from a PCG hash output.
    fn box_muller_u2(hash: u32) -> Self;

    /// `1 - exp(-2 * gamma_dt)` with cancellation-free `exp_m1` in f64 and GPU-parity `1 - c1^2` in f32.
    fn langevin_one_minus_c1_sq(gamma_dt: Self, c1: Self) -> Self;
}

impl Vec3Real<f32> for Vec3 {
    const ZERO: Self = Vec3::ZERO;
    const Z: Self = Vec3::Z;

    #[inline(always)]
    fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3::new(x, y, z)
    }
    #[inline(always)]
    fn from_f32_array(a: [f32; 3]) -> Self {
        Vec3::from_array(a)
    }
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        Vec3::dot(self, rhs)
    }
    #[inline(always)]
    fn cross(self, rhs: Self) -> Self {
        Vec3::cross(self, rhs)
    }
    #[inline(always)]
    fn length_squared(self) -> f32 {
        Vec3::length_squared(self)
    }
    #[inline(always)]
    fn length(self) -> f32 {
        Vec3::length(self)
    }
    #[inline(always)]
    fn normalize(self) -> Self {
        Vec3::normalize(self)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        Vec3::is_finite(self)
    }
    #[inline(always)]
    fn abs_max_element(self) -> f32 {
        self.abs().max_element()
    }
    #[inline(always)]
    fn x(self) -> f32 {
        self.x
    }
    #[inline(always)]
    fn y(self) -> f32 {
        self.y
    }
}

impl Vec3Real<f64> for DVec3 {
    const ZERO: Self = DVec3::ZERO;
    const Z: Self = DVec3::Z;

    #[inline(always)]
    fn new(x: f64, y: f64, z: f64) -> Self {
        DVec3::new(x, y, z)
    }
    #[inline(always)]
    fn from_f32_array(a: [f32; 3]) -> Self {
        DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]))
    }
    #[inline(always)]
    fn dot(self, rhs: Self) -> f64 {
        DVec3::dot(self, rhs)
    }
    #[inline(always)]
    fn cross(self, rhs: Self) -> Self {
        DVec3::cross(self, rhs)
    }
    #[inline(always)]
    fn length_squared(self) -> f64 {
        DVec3::length_squared(self)
    }
    #[inline(always)]
    fn length(self) -> f64 {
        DVec3::length(self)
    }
    #[inline(always)]
    fn normalize(self) -> Self {
        DVec3::normalize(self)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        DVec3::is_finite(self)
    }
    #[inline(always)]
    fn abs_max_element(self) -> f64 {
        self.abs().max_element()
    }
    #[inline(always)]
    fn x(self) -> f64 {
        self.x
    }
    #[inline(always)]
    fn y(self) -> f64 {
        self.y
    }
}

impl Real for f32 {
    type Vec3 = Vec3;

    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const TAU: Self = std::f32::consts::TAU;
    const FRAC_2_SQRT_PI: Self = std::f32::consts::FRAC_2_SQRT_PI;
    const TWO_POW_1_6: Self = TWO_POW_1_6;
    const R_SAFE_MIN: Self = R_SAFE_MIN;
    const SIGMA_RATIO_MAX: Self = SIGMA_RATIO_MAX;
    const MIE_RATIO_MIN: Self = MIE_RATIO_MIN;
    const EXP_CLAMP_MIN: Self = EXP_CLAMP_MIN;
    const EXP_CLAMP_MAX: Self = EXP_CLAMP_MAX;
    const EXP_REPULSIVE_MAX: Self = EXP_REPULSIVE_MAX;
    const SOFT_WALL_CLAMP_EPS: Self = SOFT_WALL_CLAMP_EPS;
    const BUCKINGHAM_R6_MIN: Self = BUCKINGHAM_R6_MIN;
    const INFINITY: Self = f32::INFINITY;
    const USE_HIGH_PRECISION_SERIES: bool = false;

    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_u32_trunc(self) -> u32 {
        self as u32
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline(always)]
    fn clamp(self, min: Self, max: Self) -> Self {
        f32::clamp(self, min, max)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        f32::exp(self)
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        f32::exp_m1(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        f32::ln(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        f32::ln_1p(self)
    }
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        f32::sin_cos(self)
    }
    #[inline(always)]
    fn powi(self, n: i32) -> Self {
        f32::powi(self, n)
    }
    #[inline(always)]
    fn powf(self, p: Self) -> Self {
        f32::powf(self, p)
    }
    #[inline(always)]
    fn rem_euclid(self, rhs: Self) -> Self {
        f32::rem_euclid(self, rhs)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline(always)]
    fn is_infinite(self) -> bool {
        f32::is_infinite(self)
    }
    #[inline(always)]
    fn erfc(self) -> Self {
        super::coulomb::scaled_erfc(self) * (-self * self).exp()
    }
    #[inline(always)]
    fn box_muller_u1(hash: u32) -> Self {
        ((hash as f32) / 4_294_967_296.0).clamp(1e-6, 0.999_999)
    }
    #[inline(always)]
    fn box_muller_u2(hash: u32) -> Self {
        (hash as f32) / 4_294_967_296.0
    }
    #[inline(always)]
    fn langevin_one_minus_c1_sq(_gamma_dt: Self, c1: Self) -> Self {
        (1.0 - c1 * c1).max(0.0)
    }
}

impl Real for f64 {
    type Vec3 = DVec3;

    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const TAU: Self = std::f64::consts::TAU;
    const FRAC_2_SQRT_PI: Self = std::f64::consts::FRAC_2_SQRT_PI;
    const TWO_POW_1_6: Self = 1.122_462_048_309_373;
    const R_SAFE_MIN: Self = 1.0e-4;
    const SIGMA_RATIO_MAX: Self = 20.0;
    const MIE_RATIO_MIN: Self = 1.0e-6;
    const EXP_CLAMP_MIN: Self = -60.0;
    const EXP_CLAMP_MAX: Self = 60.0;
    const EXP_REPULSIVE_MAX: Self = 30.0;
    const SOFT_WALL_CLAMP_EPS: Self = 1.0e-4;
    const BUCKINGHAM_R6_MIN: Self = 1.0e-18;
    const INFINITY: Self = f64::INFINITY;
    const USE_HIGH_PRECISION_SERIES: bool = true;

    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f64::from(v)
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        f64::from(v)
    }
    #[inline(always)]
    fn to_u32_trunc(self) -> u32 {
        self as u32
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline(always)]
    fn clamp(self, min: Self, max: Self) -> Self {
        f64::clamp(self, min, max)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        f64::exp_m1(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        f64::ln(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        f64::ln_1p(self)
    }
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        f64::sin_cos(self)
    }
    #[inline(always)]
    fn powi(self, n: i32) -> Self {
        f64::powi(self, n)
    }
    #[inline(always)]
    fn powf(self, p: Self) -> Self {
        f64::powf(self, p)
    }
    #[inline(always)]
    fn rem_euclid(self, rhs: Self) -> Self {
        f64::rem_euclid(self, rhs)
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn is_infinite(self) -> bool {
        f64::is_infinite(self)
    }
    #[inline(always)]
    fn erfc(self) -> Self {
        libm::erfc(self)
    }
    #[inline(always)]
    fn box_muller_u1(hash: u32) -> Self {
        (f64::from(hash) + 0.5) / 4_294_967_296.0
    }
    #[inline(always)]
    fn box_muller_u2(hash: u32) -> Self {
        (f64::from(hash) + 0.5) / 4_294_967_296.0
    }
    #[inline(always)]
    fn langevin_one_minus_c1_sq(gamma_dt: Self, _c1: Self) -> Self {
        -(-2.0 * gamma_dt).exp_m1()
    }
}
