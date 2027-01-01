use hive_core::GpuStatsOut;

use super::electrostatics::Extent;
use super::GpuSimulation;

impl GpuSimulation {
    pub(super) fn encode_spatial_hash(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let cell_wg = self.buffers.total_cells.div_ceil(64).max(1);
        let part_wg = self.particle_count.div_ceil(64).max(1);
        let compact = self.buffers.total_cells <= 256 && (1..=4096).contains(&self.particle_count);
        #[cfg(test)]
        let compact = compact && !self.general_grid_only;
        if compact {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact_spatial_hash"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            pass.set_pipeline(&self.pipelines.compact_cells);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.pipelines.scatter_particles);
            pass.dispatch_workgroups(part_wg, 1, 1);
            return;
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.zero_cells);
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.dispatch_workgroups(cell_wg, 1, 1);

            if self.particle_count > 0 {
                cpass.set_pipeline(&self.pipelines.count_cells);
                cpass.dispatch_workgroups(part_wg, 1, 1);
            }
        }

        // An unscanned grid would silently mix unrelated cells. Mark this
        // engine as failed so neither a trajectory nor a checkpoint can use it.
        if let Err(err) = self
            .pipelines
            .prefix_sum
            .encode(encoder, &self.buffers.prefix_sum_dispatch)
        {
            self.health
                .record(&anyhow::anyhow!("GPU prefix sum failed: {err}"));
            return;
        }

        if self.particle_count > 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_scatter"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.set_pipeline(&self.pipelines.list_particles);
            cpass.dispatch_workgroups(part_wg, 1, 1);
            cpass.set_pipeline(&self.pipelines.scatter_particles);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    /// Finds the embedding slope of every atom of `particles_b`, if the model has metals.
    pub(super) fn encode_metal_density(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        part_wg: u32,
    ) {
        let Some(density) = &self.pipelines.metal_density else {
            return;
        };
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("metal_density"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(density);
        cpass.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_offset]);
        cpass.dispatch_workgroups(part_wg, 1, 1);
    }

    /// Lists the Stillinger-Weber neighbors of `particles_b`, if the potential is in use.
    pub(super) fn encode_sw_bonds(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        part_wg: u32,
    ) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sw_build_neighbors"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
        cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
        cpass.dispatch_workgroups(part_wg, 1, 1);
    }

    pub(super) fn encode_sw_three_body(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        part_wg: u32,
    ) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        self.encode_sw_bonds(encoder, dyn_offset, part_wg);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    pub(super) fn encode_sw_three_body_indirect(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
    ) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_build_neighbors"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
            cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
    }

    pub(super) fn encode_reduce_stats(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        if self.encode_list_totals(encoder, dyn_offset) {
            return;
        }
        let wg_256 = self.particle_count.div_ceil(256).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce_stats"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.reduce_particles);
        cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_offset]);
        cpass.dispatch_workgroups(wg_256, 1, 1);

        cpass.set_pipeline(&self.pipelines.reduce_partials);
        cpass.dispatch_workgroups(1, 1, 1);
    }

    /// Submits work that brings forces or totals up to date with the particles.
    pub(super) fn submit_update(&mut self, mut encoder: wgpu::CommandEncoder) {
        if self.health.ensure_sound().is_err() {
            return;
        }
        self.health
            .encode_steps(&mut encoder, &self.buffers.particles_a, 1);
        self.queue.submit(Some(encoder.finish()));
    }

    pub(super) fn refresh_snapshot_stats(&mut self) {
        if self.particle_count == 0 {
            return;
        }
        // Snapshots carry velocity and potential energy, but no pair virials. Discard
        // any virials left over from the previous state before reducing the upload.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers.virial, 0, None);
        self.encode_reduce_stats(&mut encoder, 0);
        self.submit_update(encoder);
    }

    pub(super) fn encode_force_evaluation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        part_wg: u32,
        need_local: bool,
        sw_enabled: bool,
        a_bytes: u64,
    ) {
        if need_local {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_local_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.local_count);
            cpass.set_bind_group(0, &self.buffers.bg_local_count, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        self.encode_metal_density(encoder, 0, part_wg);
        if sw_enabled {
            self.encode_sw_three_body(encoder, 0, part_wg);
        }
        self.encode_kspace(encoder, 0, Extent::All(part_wg));

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_forces"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.compute_forces_only);
            cpass.set_bind_group(0, &self.buffers.bg_forces, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
    }

    pub(super) fn initialize_forces(&mut self) {
        if self.particle_count == 0 {
            self.queue.write_buffer(
                &self.buffers.stats_out,
                0,
                bytemuck::bytes_of(&GpuStatsOut::default()),
            );
            self.grid_dirty = false;
            self.forces_dirty = false;
            return;
        }
        let u0 = self.build_step_uniforms(self.step_count);
        self.write_uniforms(&u0);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        let need_local = self.effective_config.requires_local_count();
        if !self.encode_list_refresh(&mut encoder, true) {
            self.encode_spatial_hash(&mut encoder, 0);

            let part_wg = self.particle_count.div_ceil(64).max(1);
            let a_bytes = self.aux_bytes();
            self.encode_force_evaluation(
                &mut encoder,
                part_wg,
                need_local,
                self.effective_config.has_stillinger_weber(),
                a_bytes,
            );
        }
        self.encode_reduce_stats(&mut encoder, 0);
        self.submit_update(encoder);
        self.grid_dirty = false;
        self.forces_dirty = false;
        self.local_count_fresh = need_local;
    }
}
