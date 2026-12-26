//! Lazily specialize only uniform pair tables with a single potential.
//! The shader, layout, parameters, summation order and force caps are shared.
use std::collections::HashMap;

use hive_core::PairInteractionGpu;
use wgpu::{ComputePipeline, Device, PipelineLayout, ShaderModule};

pub(crate) struct ForceVariants {
    module: ShaderModule,
    layout: PipelineLayout,
    cache: HashMap<u32, ComputePipeline>,
    active: Option<ComputePipeline>,
}

fn homogeneous_flags(table: &[PairInteractionGpu]) -> Option<u32> {
    let flags = table.first()?.meta[0];
    if flags.count_ones() > 1 || table.iter().any(|p| p.meta[0] != flags || p.meta[3] != 0) {
        return None;
    }
    Some(flags)
}

impl ForceVariants {
    pub(super) fn new(module: ShaderModule, layout: PipelineLayout) -> Self {
        Self {
            module,
            layout,
            cache: HashMap::new(),
            active: None,
        }
    }

    /// Called at the same point as uploading a new table, including overrides
    /// and snapshot reloads. Numerical parameters are always read from the GPU.
    pub(crate) fn select(&mut self, device: &Device, table: &[PairInteractionGpu]) {
        self.active = homogeneous_flags(table).map(|flags| {
            self.cache
                .entry(flags)
                .or_insert_with(|| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("homogeneous_pair_step"),
                        layout: Some(&self.layout),
                        module: &self.module,
                        entry_point: Some("compute_forces_and_step"),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &[
                                ("FIXED_PAIR_FLAGS", f64::from(flags)),
                                ("RADIAL_SWITCHES", 0.0),
                            ],
                            ..Default::default()
                        },
                        cache: None,
                    })
                })
                .clone()
        });
    }

    pub(crate) fn pipeline<'a>(&'a self, general: &'a ComputePipeline) -> &'a ComputePipeline {
        self.active.as_ref().unwrap_or(general)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::gpu_flags::{PAIR_LENNARD_JONES, PAIR_MORSE};

    #[test]
    fn only_specialize_one_uniform_law_without_switches() {
        let mut table = [PairInteractionGpu::default(); 4];
        assert_eq!(homogeneous_flags(&[]), None);
        assert_eq!(homogeneous_flags(&table), Some(0));
        table[0].meta[0] = PAIR_MORSE;
        assert_eq!(homogeneous_flags(&table), None);
        table = [table[0]; 4];
        table[2].morse[0] = 10.0;
        assert_eq!(homogeneous_flags(&table), Some(PAIR_MORSE));
        table[2].meta[3] = PAIR_MORSE;
        assert_eq!(homogeneous_flags(&table), None);
        table[2].meta[3] = 0;
        table[2].meta[0] |= PAIR_LENNARD_JONES;
        table = [table[2]; 4];
        assert_eq!(homogeneous_flags(&table), None);
    }
}
