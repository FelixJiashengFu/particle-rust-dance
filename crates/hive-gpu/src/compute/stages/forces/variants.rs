//! Compile away unused potentials while preserving access to each pair's
//! own numerical coefficients. Retain only one specialized pipeline per engine.
use hive_core::PairInteractionGpu;
use wgpu::{ComputePipeline, Device, PipelineLayout, ShaderModule};

pub(crate) struct ForceVariants {
    module: ShaderModule,
    layout: PipelineLayout,
    active: Option<(Terms, ComputePipeline)>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct Terms {
    fixed: u32,
    possible: u32,
}

impl Terms {
    fn for_table(table: &[PairInteractionGpu]) -> Option<Self> {
        let first = table.first()?.meta[0];
        let mut possible = 0;
        let mut uniform = true;
        for p in table {
            if p.meta[3] != 0 {
                return None;
            }
            possible |= p.meta[0];
            uniform &= p.meta[0] == first;
        }
        // Small mixtures include WCA with Yukawa or Morse. If some pairs
        // are non-interacting their zero mask must still be read per pair.
        (possible.count_ones() <= 2).then_some(Self {
            fixed: if uniform { first } else { u32::MAX },
            possible,
        })
    }
}

impl ForceVariants {
    pub(super) fn new(module: ShaderModule, layout: PipelineLayout) -> Self {
        Self {
            module,
            layout,
            active: None,
        }
    }

    /// Called at the same point as uploading a new table, including overrides
    /// and snapshot reloads. Numeric-only changes reuse the selected pipeline.
    pub(crate) fn select(&mut self, device: &Device, table: &[PairInteractionGpu]) {
        let key = Terms::for_table(table);
        if key == self.active.as_ref().map(|(previous, _)| *previous) {
            return;
        }
        self.active = key.map(|terms| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("specialized_pair_step"),
                layout: Some(&self.layout),
                module: &self.module,
                entry_point: Some("compute_forces_and_step"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("FIXED_PAIR_FLAGS", f64::from(terms.fixed)),
                        ("POSSIBLE_PAIR_FLAGS", f64::from(terms.possible)),
                        ("RADIAL_SWITCHES", 0.0),
                    ],
                    ..Default::default()
                },
                cache: None,
            });
            (terms, pipeline)
        });
    }

    pub(crate) fn pipeline<'a>(&'a self, general: &'a ComputePipeline) -> &'a ComputePipeline {
        self.active.as_ref().map_or(general, |(_, p)| p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::gpu_flags::{PAIR_LENNARD_JONES, PAIR_MORSE, PAIR_WCA};

    #[test]
    fn specialize_uniform_and_mixed_tables_without_inventing_interactions() {
        let mut table = [PairInteractionGpu::default(); 4];
        assert_eq!(Terms::for_table(&[]), None);
        assert_eq!(
            Terms::for_table(&table),
            Some(Terms {
                fixed: 0,
                possible: 0
            })
        );
        table[0].meta[0] = PAIR_MORSE;
        assert_eq!(
            Terms::for_table(&table),
            Some(Terms {
                fixed: u32::MAX,
                possible: PAIR_MORSE
            })
        );
        table = [table[0]; 4];
        table[2].morse[0] = 10.0;
        assert_eq!(Terms::for_table(&table).unwrap().fixed, PAIR_MORSE);
        table[2].meta[3] = PAIR_MORSE;
        assert_eq!(Terms::for_table(&table), None);
        table[2].meta[3] = 0;
        table[2].meta[0] |= PAIR_WCA;
        let possible = PAIR_WCA | PAIR_MORSE;
        assert_eq!(
            Terms::for_table(&table),
            Some(Terms {
                fixed: u32::MAX,
                possible
            })
        );
        table = [table[2]; 4];
        assert_eq!(
            Terms::for_table(&table),
            Some(Terms {
                fixed: possible,
                possible
            })
        );
        table[0].meta[0] |= PAIR_LENNARD_JONES;
        assert_eq!(Terms::for_table(&table), None);
    }
}
