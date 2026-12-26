//! An implicit midpoint (Cayley) rotation for the velocity-dependent Lorentz force.
//! Other forces remain in the two position kicks.
use glam::Vec3;

use crate::{ParticleGpu, SpeciesGpu};

impl SpeciesGpu {
    #[inline]
    pub(crate) fn rotation_field(&self) -> Option<Vec3> {
        let [x, y, z, q] = self.magnetic_vec;
        (q != 0.0).then(|| Vec3::new(x, y, z) * q)
    }
}

impl ParticleGpu {
    /// The instantaneous force, including the Lorentz contribution computed
    /// at the current velocity, even if a thermostat just changed the latter.
    #[inline]
    pub fn reported_force(&self, species: &[SpeciesGpu]) -> [f32; 3] {
        let kick = Vec3::from_slice(&self.force_pot);
        let Some(field) = species
            .get(self.type_id() as usize)
            .and_then(SpeciesGpu::rotation_field)
        else {
            return kick.to_array();
        };
        (kick + Vec3::from_slice(&self.vel_inv_mass).cross(field)).to_array()
    }
}

/// Solve v1 - v0 = (v0 + v1) × t, t = q B h / (2m), and return h times
/// the midpoint velocity. Dotting this equation with v0 + v1 gives zero work.
#[inline]
pub(crate) fn rotate_drift(v: &mut Vec3, h: f32, inv_mass: f32, field: Option<Vec3>) -> Vec3 {
    let Some(field) = field else { return *v * h };
    let t = field * (0.5 * h * inv_mass);
    // Scale numerator and denominator together to keep t² representable.
    let inv_scale = t.abs().max_element().max(1.0).recip();
    let axis = t * inv_scale;
    let factor = 2.0 / (inv_scale * inv_scale + axis.length_squared());
    let initial = *v;
    *v += (initial * inv_scale + initial.cross(axis)).cross(axis) * factor;
    (initial + *v) * (0.5 * h)
}
