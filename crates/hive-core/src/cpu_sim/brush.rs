//! Studio's interactive tools. The GPU counterpart is common/kick_body.wgsl.
use super::{
    f32_backend::F32Sim, parallel::for_each_mut, shared_dynamics::clamp_vec3_finite_real,
    spatial_grid::min_image_vec,
};
use crate::{
    potentials::{rand_normal3_real, Real, Vec3Real},
    BoundaryMode,
};
use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum BrushMode {
    #[default]
    Off = 0,
    Attract = 1,
    Repel = 2,
    Vortex = 3,
    Heat = 4,
    Freeze = 5,
}

impl BrushMode {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BrushState {
    pub mode: BrushMode,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub radius: f32,
    pub strength: f32,
}

/// Precomputed scalar-generic brush parameters shared by f32 and f64 CPU engines.
#[derive(Copy, Clone)]
pub(super) struct BrushParams<R: Real> {
    pub mode: BrushMode,
    pub axis: R::Vec3,
    pub radius: R,
    pub strength: R,
    pub dt: R,
    pub max_force: R,
    pub noise_key: u32,
    pub is_3d: bool,
}

impl<R: Real> BrushParams<R> {
    #[inline]
    pub(super) fn new(brush: BrushState, dt: R, max_force: R, noise_key: u32, is_3d: bool) -> Self {
        let raw_axis = R::Vec3::from_f32_array(brush.direction);
        let axis = if is_3d && raw_axis.length_squared() >= R::from_f64(1e-6) {
            raw_axis.normalize()
        } else {
            R::Vec3::Z
        };
        Self {
            mode: brush.mode,
            axis,
            radius: R::from_f32(brush.radius),
            strength: R::from_f32(brush.strength),
            dt,
            max_force,
            noise_key,
            is_3d,
        }
    }
}

/// Applies one of the 5 Studio brush modes to a single particle at displacement `r = pos - center`.
#[inline(always)]
pub(super) fn apply_brush_particle<R: Real>(
    params: BrushParams<R>,
    r: R::Vec3,
    mass: R,
    orig_id: u32,
    vel: &mut R::Vec3,
    force: &mut R::Vec3,
) {
    if params.mode == BrushMode::Off || params.radius <= R::from_f64(1e-4) {
        return;
    }
    let r2 = r.length_squared();
    if r2 >= params.radius * params.radius {
        return;
    }
    let d = r2.max(R::from_f64(1e-6)).sqrt();
    let strength = params.strength * (R::ONE - d / params.radius);
    let push = r * (mass * strength / d);
    match params.mode {
        BrushMode::Off => return,
        BrushMode::Attract => *force -= push,
        BrushMode::Repel => *force += push,
        BrushMode::Vortex => *force += params.axis.cross(push),
        BrushMode::Heat => {
            let key = orig_id ^ params.noise_key ^ 0x41c6_4e6d;
            *vel += rand_normal3_real::<R>(key, params.is_3d)
                * (strength * params.dt.max(R::from_f64(1e-5)).sqrt() * R::from_f64(0.4));
        }
        BrushMode::Freeze => {
            *vel *= R::ONE - (strength * params.dt * R::TWO).clamp(R::ZERO, R::from_f64(0.95));
        }
    }
    *force = clamp_vec3_finite_real(*force, params.max_force);
}

impl F32Sim {
    pub(super) fn apply_brush(&mut self, rng_key: u32, step: u32) {
        let b = self.brush;
        if b.mode == BrushMode::Off || b.radius <= 1e-4 {
            return;
        }
        let s = &self.effective_config.simulation;
        let three = s.three_dimensions;
        let edges = s.size.as_array(three);
        let inv = self.grid.inv_box();
        let periodic = s.boundary == BoundaryMode::Periodic;
        let center = Vec3::from_array(b.position);
        let params = BrushParams::<f32>::new(
            b,
            s.dt,
            s.max_force.max(1e-3),
            step.wrapping_mul(747_796_405) ^ rng_key,
            three,
        );
        for_each_mut(&mut self.particles, 1024, |p| {
            let r = min_image_vec(
                Vec3::from_slice(&p.pos_radius),
                center,
                edges,
                inv,
                three,
                periodic,
                s.compensated_drift,
            );
            let mut v = Vec3::from_slice(&p.vel_inv_mass);
            let mut f = Vec3::from_slice(&p.force_pot);
            apply_brush_particle(
                params,
                r,
                1.0 / p.vel_inv_mass[3],
                p.orig_id(),
                &mut v,
                &mut f,
            );
            p.vel_inv_mass[..3].copy_from_slice(&v.to_array());
            p.force_pot[..3].copy_from_slice(&f.to_array());
        });
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn all_five_brush_modes_match_between_f32_and_f64() {
        let modes = [
            BrushMode::Attract,
            BrushMode::Repel,
            BrushMode::Vortex,
            BrushMode::Heat,
            BrushMode::Freeze,
        ];
        let r32 = Vec3::new(0.8, -0.5, 0.3);
        let r64 = DVec3::new(f64::from(r32.x), f64::from(r32.y), f64::from(r32.z));
        let v_init32 = Vec3::new(1.2, -0.7, 0.4);
        let v_init64 = DVec3::new(
            f64::from(v_init32.x),
            f64::from(v_init32.y),
            f64::from(v_init32.z),
        );
        let f_init32 = Vec3::new(-0.3, 0.9, -0.2);
        let f_init64 = DVec3::new(
            f64::from(f_init32.x),
            f64::from(f_init32.y),
            f64::from(f_init32.z),
        );

        for mode in modes {
            let brush = BrushState {
                mode,
                position: [0.0; 3],
                direction: [0.2, 0.4, 0.9],
                radius: 3.0,
                strength: 4.5,
            };
            let p32 = BrushParams::<f32>::new(brush, 0.005, 500.0, 12345, true);
            let p64 = BrushParams::<f64>::new(brush, f64::from(0.005_f32), 500.0, 12345, true);
            let (mut v32, mut f32_v) = (v_init32, f_init32);
            let (mut v64, mut f64_v) = (v_init64, f_init64);
            apply_brush_particle(p32, r32, 2.0_f32, 7, &mut v32, &mut f32_v);
            apply_brush_particle(p64, r64, 2.0_f64, 7, &mut v64, &mut f64_v);

            let v_err = (DVec3::new(f64::from(v32.x), f64::from(v32.y), f64::from(v32.z)) - v64)
                .length()
                / v64.length().max(1.0);
            let f_err = (DVec3::new(f64::from(f32_v.x), f64::from(f32_v.y), f64::from(f32_v.z))
                - f64_v)
                .length()
                / f64_v.length().max(1.0);
            assert!(
                v_err < 1e-5,
                "brush {mode:?} velocity mismatch: f32={v32:?} f64={v64:?} err={v_err:.3e}"
            );
            assert!(
                f_err < 1e-5,
                "brush {mode:?} force mismatch: f32={f32_v:?} f64={f64_v:?} err={f_err:.3e}"
            );
        }
    }
}
