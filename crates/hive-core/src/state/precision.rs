//! Native CPU state. The single-precision viewport and trajectory are projections
//! of these records, never inputs to the next integration step.
use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use serde::Serialize;

use crate::ParticleGpu;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable, Serialize)]
pub struct ParticleF64 {
    pub id: u32,
    pub kind: u32,
    pub position: DVec3,
    pub unwrapped: DVec3,
    pub velocity: DVec3,
    pub force: DVec3,
    pub mass: f64,
    pub potential_energy: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PrecisionState {
    pub particles: Vec<ParticleF64>,
    pub virial: f64,
}

impl PrecisionState {
    pub(crate) fn validate(&self, display: &[ParticleGpu]) -> Result<()> {
        ensure!(self.virial.is_finite(), "Non-finite cpu-f64 virial");
        ensure!(
            self.particles.len() == display.len(),
            "Wrong cpu-f64 particle count"
        );
        for (p, q) in self.particles.iter().zip(display) {
            ensure!(
                p.id == q.orig_id() && p.kind == q.type_id(),
                "The cpu-f64 checkpoint and the display records disagree about particle identity"
            );
            ensure!(
                p.position.is_finite()
                    && p.unwrapped.is_finite()
                    && p.velocity.is_finite()
                    && p.force.is_finite()
                    && p.mass.is_finite()
                    && p.mass > 0.0
                    && p.potential_energy.is_finite(),
                "Invalid cpu-f64 record for particle {}",
                p.id
            );
        }
        Ok(())
    }
}
