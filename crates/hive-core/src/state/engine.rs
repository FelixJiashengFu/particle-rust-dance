//! The complete dynamic state of an engine, for checkpoints.

use anyhow::{ensure, Context};
use bytemuck::{Pod, Zeroable};

use super::{ParticleF64, PrecisionState};
use crate::barostat::BarostatCounts;
use crate::config::BoxSize;
use crate::dynamics::DynamicsState;
use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, ParticleGpu};

/// Everything besides the configuration and the seed that the next step depends on.
///
/// The particles keep the order in memory of their engine. That order decides how the forces are
/// rounded, so that only a state that preserves it continues exactly like the original run.
/// Random numbers are functions of the seed, the step and the particle, and have no state.
#[derive(Debug, Clone)]
pub struct EngineState {
    pub step: u64,
    pub sim_time: f64,
    /// The live box.
    pub box_size: BoxSize,
    pub nose_hoover_xi: f32,
    /// Reductions of the last force evaluation. The virial exists nowhere else.
    pub stats: GpuStatsOut,
    pub volume_moves: BarostatCounts,
    /// Exchanged energy and the state of a minimization. All zeros in other runs.
    pub dynamics: DynamicsState,
    pub particles: Vec<ParticleGpu>,
    /// N primary records followed, only in compensated mode, by two residuals per particle.
    pub aux: Vec<AuxParticleGpu>,
    /// Exact working state for cpu-f64. Other engines only use the portable records.
    pub precise: Option<PrecisionState>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Header {
    step: u64,
    sim_time: f64,
    particles: u64,
    volume_moves: [u64; 3],
    box_size: [f32; 3],
    nose_hoover_xi: f32,
    stats: GpuStatsOut,
}

const HEADER_BYTES: usize = std::mem::size_of::<Header>();
const PARTICLE_BYTES: usize = std::mem::size_of::<ParticleGpu>();
const AUX_BYTES: usize = std::mem::size_of::<AuxParticleGpu>();
// Counts are bounded by u32. An explicit layout bit prevents a truncated
// compensated checkpoint from being accepted as a legacy state.
const RESIDUALS: u64 = 1 << 63;
// Set when a `DynamicsState` follows the header. Runs that do not need one keep the layout and
// the bytes of earlier versions.
const DYNAMICS: u64 = 1 << 62;
// One virial and N double-precision records at the end. Never infer the
// presence of these records from a file length, which can be truncated.
const PRECISE: u64 = 1 << 61;
const DOUBLE_BYTES: usize = std::mem::size_of::<ParticleF64>();
const DYNAMICS_BYTES: usize = std::mem::size_of::<DynamicsState>();

fn read_all<T: Pod>(bytes: &[u8]) -> Vec<T> {
    bytes
        .chunks_exact(std::mem::size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .collect()
}

impl EngineState {
    /// All values with all their bits, little-endian as on every supported platform.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_to(&mut bytes);
        bytes
    }

    /// Appends [`Self::to_bytes`] to `out` without another copy of the particles.
    pub fn append_to(&self, out: &mut Vec<u8>) {
        let moves = self.volume_moves;
        let flag = |set: bool, bit: u64| if set { bit } else { 0 };
        let dynamics = Some(self.dynamics).filter(|state| *state != DynamicsState::default());
        let header = Header {
            step: self.step,
            sim_time: self.sim_time,
            particles: self.particles.len() as u64
                | flag(self.aux.len() > self.particles.len(), RESIDUALS)
                | flag(dynamics.is_some(), DYNAMICS)
                | flag(self.precise.is_some(), PRECISE),
            volume_moves: [moves.attempted, moves.accepted, moves.too_small],
            box_size: [
                self.box_size.width,
                self.box_size.height,
                self.box_size.depth,
            ],
            nose_hoover_xi: self.nose_hoover_xi,
            stats: self.stats,
        };
        let particles = bytemuck::cast_slice(&self.particles);
        let aux = bytemuck::cast_slice(&self.aux);
        let extra = self
            .precise
            .as_ref()
            .map_or(0, |p| 8 + p.particles.len() * DOUBLE_BYTES);
        out.reserve_exact(HEADER_BYTES + DYNAMICS_BYTES + particles.len() + aux.len() + extra);
        out.extend_from_slice(bytemuck::bytes_of(&header));
        if let Some(dynamics) = &dynamics {
            out.extend_from_slice(bytemuck::bytes_of(dynamics));
        }
        out.extend_from_slice(particles);
        out.extend_from_slice(aux);
        if let Some(state) = &self.precise {
            out.extend_from_slice(&state.virial.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&state.particles));
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let (header, rest) = bytes
            .split_at_checked(HEADER_BYTES)
            .context("the engine state is too short")?;
        let header: Header = bytemuck::pod_read_unaligned(header);
        let (dynamics, rest) = if header.particles & DYNAMICS == 0 {
            (DynamicsState::default(), rest)
        } else {
            let (state, rest) = rest
                .split_at_checked(DYNAMICS_BYTES)
                .context("the engine state is too short")?;
            (bytemuck::pod_read_unaligned(state), rest)
        };
        let count = usize::try_from(header.particles & !(RESIDUALS | DYNAMICS | PRECISE))?;
        let records = AuxParticleGpu::records_per_particle(header.particles & RESIDUALS != 0);
        let has_precise = header.particles & PRECISE != 0;
        let record = PARTICLE_BYTES + AUX_BYTES * records;
        let extra = if has_precise { DOUBLE_BYTES } else { 0 };
        let header_len = if has_precise { 8 } else { 0 };
        ensure!(
            count
                .checked_mul(record + extra)
                .and_then(|n| n.checked_add(header_len))
                == Some(rest.len()),
            "the engine state does not have the size of {count} particles"
        );
        let (portable, extra) = rest.split_at(count * record);
        let (particles, aux) = portable.split_at(count * PARTICLE_BYTES);
        let particles: Vec<ParticleGpu> = read_all(particles);
        let precise = if has_precise {
            let (virial, data) = extra.split_at(8);
            let state = PrecisionState {
                virial: f64::from_le_bytes(virial.try_into()?),
                particles: read_all(data),
            };
            state.validate(&particles)?;
            Some(state)
        } else {
            None
        };
        let [width, height, depth] = header.box_size;
        let [attempted, accepted, too_small] = header.volume_moves;
        Ok(Self {
            step: header.step,
            sim_time: header.sim_time,
            box_size: BoxSize {
                width,
                height,
                depth,
            },
            nose_hoover_xi: header.nose_hoover_xi,
            stats: header.stats,
            volume_moves: BarostatCounts {
                attempted,
                accepted,
                too_small,
            },
            dynamics,
            particles,
            precise,
            aux: read_all(aux),
        })
    }

    /// Refuses a state that cannot belong to an engine with `particles` particles.
    pub fn ensure_particles(&self, particles: usize) -> anyhow::Result<()> {
        self.ensure_layout(particles, self.aux.len() > self.particles.len())
    }

    /// Check both particle count and auxiliary layout before changing any live state.
    pub fn ensure_layout(&self, particles: usize, compensated: bool) -> anyhow::Result<()> {
        ensure!(
            self.particles.len() == particles,
            "the saved state has {} particles instead of {particles}",
            self.particles.len()
        );
        ensure!(
            particles.checked_mul(AuxParticleGpu::records_per_particle(compensated))
                == Some(self.aux.len()),
            "the saved auxiliary state does not match compensatedDrift={compensated} for {particles} particles"
        );
        if let Some(state) = &self.precise {
            state.validate(&self.particles)?;
        }
        Ok(())
    }
}
