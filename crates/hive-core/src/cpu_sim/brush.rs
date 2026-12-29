//! Studio's interactive tools. The GPU counterpart is common/kick_body.wgsl.
use super::{
    clamp_vec3_finite, parallel::for_each_mut, spatial_grid::min_image_vec, CpuSimulation,
};
use crate::{potentials::rand_normal3, BoundaryMode};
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

impl CpuSimulation {
    pub fn set_brush(&mut self, brush: BrushState) {
        self.brush = brush;
    }

    pub(super) fn apply_brush(&mut self, rng_key: u32, step: u32) {
        let b = self.brush;
        if b.radius <= 1e-4 {
            return;
        }
        let s = &self.effective_config.simulation;
        let three = s.three_dimensions;
        let edges = s.size.as_array(three);
        let inv = self.grid.inv_box();
        let periodic = s.boundary == BoundaryMode::Periodic;
        let center = Vec3::from_array(b.position);
        let axis = Vec3::from_array(b.direction);
        let axis = if three && axis.length_squared() >= 1e-6 {
            axis.normalize()
        } else {
            Vec3::Z
        };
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
            let r2 = r.length_squared();
            if r2 >= b.radius * b.radius {
                return;
            }
            let d = r2.max(1e-6).sqrt();
            let strength = b.strength * (1.0 - d / b.radius);
            let mut v = Vec3::from_slice(&p.vel_inv_mass);
            let mut f = Vec3::from_slice(&p.force_pot);
            let magnitude = strength / p.vel_inv_mass[3];
            match b.mode {
                BrushMode::Off => return,
                BrushMode::Attract => f -= (r / d) * magnitude,
                BrushMode::Repel => f += (r / d) * magnitude,
                BrushMode::Vortex => f += axis.cross(r / d) * magnitude,
                BrushMode::Heat => {
                    let key = p.orig_id() ^ step.wrapping_mul(747_796_405) ^ rng_key ^ 0x41c6_4e6d;
                    v += rand_normal3(key, three) * (strength * s.dt.max(1e-5).sqrt() * 0.4);
                }
                BrushMode::Freeze => v *= 1.0 - (strength * s.dt * 2.0).clamp(0.0, 0.95),
            }
            p.vel_inv_mass[..3].copy_from_slice(&v.to_array());
            let f = clamp_vec3_finite(f, s.max_force.max(1e-3));
            p.force_pot[..3].copy_from_slice(&f.to_array());
        });
    }
}
