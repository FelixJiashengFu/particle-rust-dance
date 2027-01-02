//! Individual external fields and SoftWall boundary force evaluators.

use glam::Vec3;

use crate::gpu_types::{
    SpeciesGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
};

use super::pairwise::wca_real;
use super::scalar::{Real, Vec3Real};

/// Generic evaluator for all 5 individual/external forces acting on a particle.
/// Returns `(potential_energy_contrib, force_vec)`.
#[inline]
pub(crate) fn eval_individual_forces_real<R: Real>(
    species: &SpeciesGpu,
    pos: R::Vec3,
    vel: R::Vec3,
    is_3d: bool,
) -> (R, R::Vec3) {
    let flags = species.convert_meta[1] as u32;
    if flags == 0 {
        return (R::ZERO, R::Vec3::ZERO);
    }
    let mass = R::from_f32(species.phys[1]);
    let charge = species.phys[3];
    let mut pe = R::ZERO;
    let mut f = R::Vec3::ZERO;

    if flags & INDIV_GRAVITY != 0 {
        let g = R::Vec3::from_f32_array([
            species.gravity_vec[0],
            species.gravity_vec[1],
            species.gravity_vec[2],
        ]);
        let fg = g * mass;
        f += fg;
        pe -= fg.dot(pos);
    }
    if flags & INDIV_ELECTRIC != 0 {
        let e = R::Vec3::from_f32_array([
            species.electric_vec[0],
            species.electric_vec[1],
            species.electric_vec[2],
        ]);
        let q = R::from_f32(if charge.abs() > 1e-6 { charge } else { 1.0 });
        let fe = e * q;
        f += fe;
        pe -= fe.dot(pos);
    }
    if flags & INDIV_MAGNETIC != 0 {
        let b = R::Vec3::from_f32_array([
            species.magnetic_vec[0],
            species.magnetic_vec[1],
            species.magnetic_vec[2],
        ]);
        let q = R::from_f32(if charge.abs() > 1e-6 { charge } else { 1.0 });
        // Magnetic Lorentz force does zero work (no PE change)
        f += vel.cross(b) * q;
    }
    if flags & INDIV_VORTEX != 0 {
        let center = R::Vec3::from_f32_array([
            species.vortex_params[0],
            species.vortex_params[1],
            species.vortex_params[2],
        ]);
        let strength = R::from_f32(species.vortex_params[3]);
        let inward = R::from_f32(species.gravity_vec[3]);
        let d = pos - center;
        // Swirl around Z axis in XY plane
        let r_xy = R::Vec3::new(d.x(), d.y(), R::ZERO);
        let dist2 = r_xy.length_squared().max(R::ONE);
        let dist = dist2.sqrt();
        let tang = R::Vec3::new(-d.y(), d.x(), R::ZERO) / dist;
        f += tang * strength - r_xy * (inward / dist);
    }
    if flags & INDIV_HARMONIC_TRAP != 0 {
        let center = R::Vec3::from_f32_array([
            species.trap_params[0],
            species.trap_params[1],
            species.trap_params[2],
        ]);
        let k = R::from_f32(species.trap_params[3]);
        let mut d = pos - center;
        if !is_3d {
            d[2] = R::ZERO;
        }
        f -= d * k;
        pe += R::HALF * k * d.length_squared();
    }
    if !is_3d {
        f[2] = R::ZERO;
    }
    (pe, f)
}

/// Evaluates all 5 individual/external forces acting on a particle.
/// Returns `(potential_energy_contrib, force_vec)`.
pub fn eval_individual_forces(
    species: &SpeciesGpu,
    pos: Vec3,
    vel: Vec3,
    is_3d: bool,
) -> (f32, Vec3) {
    eval_individual_forces_real(species, pos, vel, is_3d)
}

/// Generic SoftWall WCA boundary force and potential energy evaluator.
#[inline]
pub(crate) fn eval_soft_wall_forces_real<R: Real>(
    pos: R::Vec3,
    box_size: [R; 3],
    is_3d: bool,
    wall_sigma: R,
    wall_epsilon: R,
    max_force: R,
) -> (R, R::Vec3) {
    let min_dim = R::from_f64(1e-3);
    let floor = R::from_f64(-0.09);
    let offset = R::from_f64(0.1);
    let max_f = max_force.max(min_dim);
    let axes = if is_3d { 3 } else { 2 };

    let mut force = R::Vec3::ZERO;
    let mut pe = R::ZERO;

    for axis in 0..axes {
        let edge = box_size[axis].max(min_dim);
        let (v0, f0) = wca_real(pos[axis].max(floor) + offset, wall_sigma, wall_epsilon);
        let (v1, f1) = wca_real(
            (edge - pos[axis]).max(floor) + offset,
            wall_sigma,
            wall_epsilon,
        );
        force[axis] += f0.clamp(-max_f, max_f) - f1.clamp(-max_f, max_f);
        pe += v0 + v1;
    }

    (pe, force)
}

/// Evaluates SoftWall WCA boundary forces and potential energy mirroring `forces_and_step.wgsl`.
///
/// Each wall distance is floored with `dist.max(-0.09) + 0.1` and each wall's scalar force
/// is clamped to `[-max_force, max_force]` before accumulation.
/// Returns `(potential_energy, force_vec)`.
#[inline]
pub fn eval_soft_wall_forces(
    pos: Vec3,
    box_size: [f32; 3],
    is_3d: bool,
    wall_sigma: f32,
    wall_epsilon: f32,
    max_force: f32,
) -> (f32, Vec3) {
    eval_soft_wall_forces_real(pos, box_size, is_3d, wall_sigma, wall_epsilon, max_force)
}
