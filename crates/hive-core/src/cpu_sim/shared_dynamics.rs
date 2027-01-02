//! Scalar-generic boundary conditions, vector clamping, and thermostat helpers shared by f32 and f64 CPU engines.
#![forbid(unsafe_code)]

use crate::config::{BoundaryMode, SimulationConfig};
use crate::dynamics::{degrees_of_freedom, rescale_factor, RescaleDraw};
use crate::potentials::{derive_rng_seed, rand_normal3_real, Real, Vec3Real};

/// Wraps a coordinate into `[0, edge)` while guarding against `rem_euclid` returning `edge`
/// for tiny negative inputs.
#[inline(always)]
pub(super) fn wrap_axis<R: Real>(x: R, edge: R) -> R {
    if x >= R::ZERO && x < edge {
        return x;
    }
    let y = x.rem_euclid(edge);
    if y < edge {
        y
    } else {
        R::ZERO
    }
}

/// Reflects a single axis against `[0, size]` with specular velocity reversal and wall clamping.
#[inline(always)]
pub(super) fn reflect_axis<R: Real>(position: R, velocity: R, size: R) -> (R, R) {
    let size = size.max(R::from_f64(1e-3));
    let eps = R::from_f64(1e-5);
    let (position, velocity) = if !(position <= R::ZERO || position >= size) {
        (position, velocity)
    } else if position.is_infinite() {
        (R::ZERO, -velocity.abs())
    } else {
        let mut phase = position.abs();
        if phase - size >= size {
            phase = phase % (R::TWO * size);
        }
        if phase >= size {
            (size - (phase - size), -velocity.abs())
        } else {
            (phase, velocity.abs())
        }
    };
    (position.clamp(eps, size - eps), velocity)
}

/// Applies Periodic, Reflect, or SoftWall boundary conditions to `(pos, vel, unwrapped)`.
#[inline(always)]
pub(super) fn apply_boundary_real<R: Real>(
    pos: &mut R::Vec3,
    vel: &mut R::Vec3,
    unwrapped: &mut R::Vec3,
    boundary: BoundaryMode,
    box_arr: [R; 3],
    is_3d: bool,
) {
    let axes = if is_3d { 3 } else { 2 };
    match boundary {
        BoundaryMode::Periodic => {
            for axis in 0..axes {
                pos[axis] = wrap_axis(pos[axis], box_arr[axis]);
            }
        }
        BoundaryMode::SoftWall => {
            let eps = R::SOFT_WALL_CLAMP_EPS;
            for axis in 0..axes {
                pos[axis] = pos[axis].clamp(eps, (box_arr[axis] - eps).max(eps));
            }
            *unwrapped = *pos;
        }
        BoundaryMode::Reflect => {
            for axis in 0..axes {
                (pos[axis], vel[axis]) = reflect_axis(pos[axis], vel[axis], box_arr[axis]);
            }
            *unwrapped = *pos;
        }
    }
}

/// Clamps `v` to length `<= max_len`, returning zero if `v` is non-finite.
#[inline(always)]
pub(super) fn clamp_vec3_finite_real<R: Real>(v: R::Vec3, max_len: R) -> R::Vec3 {
    if !v.is_finite() {
        return R::Vec3::ZERO;
    }
    let max_comp = v.abs_max_element();
    // In three dimensions |v| <= sqrt(3) max(|v_i|). A factor of two
    // leaves room for rounding and skips normalization on ordinary steps.
    if max_comp == R::ZERO || max_comp <= R::HALF * max_len {
        return v;
    }
    let scaled = v / max_comp;
    let s_len = scaled.length();
    let len = s_len * max_comp;
    if !len.is_finite() {
        return if s_len > R::ZERO && s_len.is_finite() {
            (scaled / s_len) * max_len
        } else {
            R::Vec3::ZERO
        };
    }
    if len > max_len {
        (scaled / s_len) * max_len
    } else {
        v
    }
}

/// Berendsen velocity rescaling factor for a single step.
#[inline(always)]
pub(super) fn berendsen_scale<R: Real>(dt: R, strength: R, target_v2: R, mean_v2: R) -> R {
    (R::ONE + (dt * strength) * (target_v2 / mean_v2.max(R::from_f64(0.1)) - R::ONE))
        .max(R::from_f64(0.01))
        .sqrt()
}

/// Returns `(damping_c1, noise_variance)` for an Ornstein-Uhlenbeck Langevin bath step.
#[inline(always)]
pub(super) fn langevin_bath_factors<R: Real>(gamma: R, dt: R, target_kt: R) -> (R, R) {
    let gamma_dt = (gamma.max(R::ZERO) * dt).clamp(R::ZERO, R::from_f64(40.0));
    let c1 = (-gamma_dt).exp();
    let variance = R::langevin_one_minus_c1_sq(gamma_dt, c1) * target_kt;
    (c1, variance)
}

/// Applies one Ornstein-Uhlenbeck Langevin velocity update `v <- c1 * v + sqrt(variance / m) * N(0, I)`.
#[inline(always)]
pub(super) fn apply_langevin_kick<R: Real>(
    vel: &mut R::Vec3,
    inv_mass: R,
    c1: R,
    variance: R,
    noise_seed: u32,
    is_3d: bool,
) {
    let sigma_v = (variance * inv_mass).max(R::ZERO).sqrt();
    let noise = rand_normal3_real::<R>(noise_seed, is_3d);
    *vel = *vel * c1 + noise * sigma_v;
    if !is_3d {
        vel[2] = R::ZERO;
    }
}

/// Computes `(delta_ke_fraction, velocity_delta_factor)` for a canonical velocity-rescaling step.
#[inline]
pub(super) fn velocity_rescale_step(
    seed: u64,
    step: u64,
    cfg: &SimulationConfig,
    count: usize,
    target_kt: f64,
    dt: f64,
    kinetic: f64,
) -> (f64, f64) {
    let draw = RescaleDraw::new(
        derive_rng_seed(seed),
        step,
        degrees_of_freedom(cfg, count),
        target_kt,
        dt,
        f64::from(cfg.simulation.thermostat_tau),
    );
    let delta = draw.delta(kinetic);
    (delta, rescale_factor(delta))
}
