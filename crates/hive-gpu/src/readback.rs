//! Non-blocking double-buffered GPU staging rings for snapshot and single-particle readbacks.

mod inspect;
mod ring;
mod snapshot;
mod sync_staging;
#[cfg(test)]
mod tests;

use bytemuck::{Pod, Zeroable};
use hive_core::{
    AuxParticleGpu, BoxSize, GpuStatsOut, ParticleGpu, ParticleSnapshot, SimulationConfig,
};

pub use crate::frame_readback::{CompletedFrame, FrameReadbackRing};
pub(crate) use inspect::{InspectReadbackRequest, InspectReadbackRing};
pub(crate) use snapshot::{SnapshotReadbackRequest, SnapshotReadbackRing};
pub(crate) use sync_staging::{
    map_buffer_read_after, map_buffer_read_sync, SyncSnapshotReadbackRequest, SyncSnapshotStaging,
};

/// Test-only synchronization for one batch of staging copies. A busy software
/// adapter can finish the copy after a short host-side polling deadline. Wait
/// for wgpu to service its callbacks, with a finite timeout for a stuck device.
#[cfg(test)]
pub(crate) fn wait_for_readback_callbacks(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(60)),
        })
        .expect("GPU readback submission and mapping callbacks must finish");
}

/// Like [`wgpu::Device::poll`], but the loss of the device is an error.
pub(crate) fn poll_device(device: &wgpu::Device, poll: wgpu::PollType) -> anyhow::Result<()> {
    without_panic(|| device.poll(poll)).map(|_| ())
}

/// wgpu has no error for a device that is lost during a wait and panics instead.
fn without_panic<T>(wait: impl FnOnce() -> Result<T, wgpu::PollError>) -> anyhow::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(wait))
        .map_err(|_| anyhow::anyhow!("the GPU device was lost while the program waited for it"))?
        .map_err(anyhow::Error::from)
}

/// Steps that the GPU carried out by the time of a readback, and those submitted before it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepCounts {
    pub done: u32,
    pub submitted: u32,
}

/// Statistics and the step counter, next to each other in a staging buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub(crate) struct StatsAndSteps {
    pub stats: GpuStatsOut,
    pub steps_done: u32,
}

impl StatsAndSteps {
    pub(crate) const BYTES: u64 = std::mem::size_of::<Self>() as u64;

    pub(crate) fn encode_copy(
        encoder: &mut wgpu::CommandEncoder,
        stats: &wgpu::Buffer,
        counter: &wgpu::Buffer,
        staging: &wgpu::Buffer,
    ) {
        let stats_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
        encoder.copy_buffer_to_buffer(stats, 0, staging, 0, stats_bytes);
        encoder.copy_buffer_to_buffer(counter, 0, staging, stats_bytes, 4);
    }

    pub(crate) fn from_staging(data: &[u8], label: &str) -> anyhow::Result<Self> {
        data.get(..Self::BYTES as usize)
            .map(bytemuck::pod_read_unaligned)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "GPU readback `{label}` truncated: got {} bytes, expected {}",
                    data.len(),
                    Self::BYTES
                )
            })
    }
}

/// Number of reusable staging slots in each asynchronous readback ring.
pub const READBACK_RING_SLOTS: usize = 2;

/// 16-byte uniform parameters for `pick_particle.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PickParamsGpu {
    pub target_orig_id: u32,
    pub particle_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 96-byte output record written by `pick_particle.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PickedParticleGpu {
    pub particle: ParticleGpu,
    pub aux: AuxParticleGpu,
    /// `[found (0/1), orig_id, sorted_idx, 0]`
    pub meta: [u32; 4],
}

/// Raw unsorted GPU buffers returned by a non-blocking snapshot readback.
#[derive(Debug, Clone)]
pub struct RawSnapshotReadback {
    pub buffer_generation: u64,
    pub step: u64,
    pub sim_time: f64,
    /// The box when the copy was made. At constant pressure the live box moves on.
    pub box_size: BoxSize,
    pub stats: GpuStatsOut,
    pub particles: Vec<ParticleGpu>,
    pub aux: Vec<AuxParticleGpu>,
}

impl RawSnapshotReadback {
    /// The canonical snapshot, in the box that was live when the copy was made.
    pub fn into_snapshot(self, cfg: &SimulationConfig) -> ParticleSnapshot {
        let box_size = self.box_size.as_array(cfg.simulation.three_dimensions);
        let snapshot =
            build_particle_snapshot(self.particles, self.aux, cfg, self.step, self.sim_time);
        ParticleSnapshot {
            box_size,
            ..snapshot
        }
    }
}

/// Single particle record returned by the targeted GPU inspection readback.
#[derive(Debug, Clone, Copy)]
pub struct InspectedParticle {
    pub buffer_generation: u64,
    pub step: u64,
    pub sim_time: f64,
    pub orig_id: u32,
    pub particle: ParticleGpu,
    pub aux: AuxParticleGpu,
}

/// Converts raw unsorted GPU particle and aux arrays into a canonical `ParticleSnapshot`
/// sorted by `orig_id`, matching `GpuSimulation::readback_snapshot()` identically.
pub fn build_particle_snapshot(
    raw_p: Vec<ParticleGpu>,
    raw_a: Vec<AuxParticleGpu>,
    cfg: &SimulationConfig,
    step: u64,
    sim_time: f64,
) -> ParticleSnapshot {
    ParticleSnapshot::from_readback(&raw_p, &raw_a, cfg, step, sim_time)
}
