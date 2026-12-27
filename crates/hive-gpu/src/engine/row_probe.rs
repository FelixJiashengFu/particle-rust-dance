//! Reads the length of the longest neighbor row without waiting for the GPU.

use std::sync::{Arc, OnceLock};

use crate::compute::list_buffers::COUNTERS_OFFSET;

pub(super) struct RowProbe {
    staging: wgpu::Buffer,
    /// Set by the callback of the mapping: whether it succeeded.
    mapped: Option<Arc<OnceLock<bool>>>,
}

impl RowProbe {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("list_row_probe"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            mapped: None,
        }
    }

    /// Copies the length in the state of a list, unless an earlier copy is still under way.
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder, state: &wgpu::Buffer) {
        if self.mapped.is_none() {
            encoder.copy_buffer_to_buffer(state, COUNTERS_OFFSET + 4, &self.staging, 0, 4);
        }
    }

    /// Asks for the copy after the commands of [`Self::encode`] were submitted.
    pub(super) fn submitted(&mut self) {
        if self.mapped.is_some() {
            return;
        }
        let mapped = Arc::new(OnceLock::new());
        let seen = Arc::clone(&mapped);
        self.staging
            .map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = seen.set(result.is_ok());
            });
        self.mapped = Some(mapped);
    }

    /// The length, once for every copy that has arrived.
    pub(super) fn take(&mut self) -> Option<u32> {
        let succeeded = *self.mapped.as_ref()?.get()?;
        self.mapped = None;
        if !succeeded {
            return None;
        }
        let longest = self
            .staging
            .get_mapped_range(..)
            .ok()
            .map(|view| bytemuck::pod_read_unaligned::<u32>(&view));
        self.staging.unmap();
        longest
    }
}
