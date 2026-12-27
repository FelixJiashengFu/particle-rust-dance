//! Compile away unused potentials while preserving access to each pair's
//! own numerical coefficients. Retain only one specialized pipeline per engine.
use crate::compute::PairPrecision;
use hive_core::gpu_flags::PAIR_SUTTON_CHEN;
use hive_core::PairInteractionGpu;
use wgpu::{ComputePipeline, Device, PipelineLayout, ShaderModule};

pub(crate) struct ForceVariants {
    module: ShaderModule,
    layout: PipelineLayout,
    active: Option<(Terms, ComputePipeline)>,
    /// The same without the half-kick, for energy minimization. Other force evaluations between
    /// two steps are rare and keep the general pipeline.
    forces_only: Option<ComputePipeline>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct Terms {
    fixed: u32,
    possible: u32,
    switched: bool,
    precision: PairPrecision,
}

impl Terms {
    fn for_table(table: &[PairInteractionGpu], precision: PairPrecision) -> Option<Self> {
        let first = table.first()?.meta[0];
        let mut possible = 0;
        let mut uniform = true;
        let mut switched = false;
        for p in table {
            switched |= p.meta[3] != 0;
            possible |= p.meta[0];
            uniform &= p.meta[0] == first;
        }
        // Metals always have a window. Other switched models keep the general pipeline and with it
        // the rounding of their earlier trajectories.
        if switched && possible & PAIR_SUTTON_CHEN == 0 {
            return None;
        }
        // Small mixtures include WCA with Yukawa or Morse. If some pairs
        // are non-interacting their zero mask must still be read per pair.
        (possible.count_ones() <= 2).then_some(Self {
            fixed: if uniform { first } else { u32::MAX },
            possible,
            switched,
            precision,
        })
    }
}

impl Terms {
    fn constants(self) -> [(&'static str, f64); 4] {
        [
            ("FIXED_PAIR_FLAGS", f64::from(self.fixed)),
            ("POSSIBLE_PAIR_FLAGS", f64::from(self.possible)),
            self.precision.constant(),
            ("RADIAL_SWITCHES", f64::from(u8::from(self.switched))),
        ]
    }
}

/// Pipeline constants that leave out the potentials a table does not use. Tables with many
/// potentials or with switching functions get the general code.
pub(crate) fn pair_constants(
    table: &[PairInteractionGpu],
    precision: PairPrecision,
) -> Vec<(&'static str, f64)> {
    match Terms::for_table(table, precision) {
        Some(terms) => terms.constants().to_vec(),
        None => vec![precision.constant()],
    }
}

impl ForceVariants {
    pub(super) fn new(module: ShaderModule, layout: PipelineLayout) -> Self {
        Self {
            module,
            layout,
            active: None,
            forces_only: None,
        }
    }

    /// Called at the same point as uploading a new table, including overrides
    /// and snapshot reloads. Numeric-only changes reuse the selected pipeline.
    pub(crate) fn select(
        &mut self,
        device: &Device,
        table: &[PairInteractionGpu],
        precision: PairPrecision,
    ) {
        let key = Terms::for_table(table, precision);
        if key == self.active.as_ref().map(|(previous, _)| *previous) {
            return;
        }
        self.forces_only = None;
        self.active = key.map(|terms| {
            let entry = "compute_forces_and_step";
            (terms, self.specialize(device, terms, entry))
        });
    }

    fn specialize(&self, device: &Device, terms: Terms, entry: &str) -> ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("specialized_pair_step"),
            layout: Some(&self.layout),
            module: &self.module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &terms.constants(),
                ..Default::default()
            },
            cache: None,
        })
    }

    /// Specializes the pass without the half-kick for the selected table.
    pub(crate) fn prepare_forces_only(&mut self, device: &Device) {
        if let (Some((terms, _)), None) = (&self.active, &self.forces_only) {
            let pipeline = self.specialize(device, *terms, "compute_forces_only");
            self.forces_only = Some(pipeline);
        }
    }

    pub(crate) fn forces_only<'a>(&'a self, general: &'a ComputePipeline) -> &'a ComputePipeline {
        self.forces_only.as_ref().unwrap_or(general)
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
        let profile = |p: &[PairInteractionGpu]| {
            Terms::for_table(p, PairPrecision::default()).map(|t| (t.fixed, t.possible))
        };
        assert_eq!(profile(&[]), None);
        assert_eq!(profile(&table), Some((0, 0)));
        table[0].meta[0] = PAIR_MORSE;
        assert_eq!(profile(&table), Some((u32::MAX, PAIR_MORSE)));
        table = [table[0]; 4];
        table[2].morse[0] = 10.0;
        assert_eq!(profile(&table), Some((PAIR_MORSE, PAIR_MORSE)));
        assert_ne!(
            Terms::for_table(
                &table,
                PairPrecision {
                    images: true,
                    ..Default::default()
                }
            ),
            Terms::for_table(&table, PairPrecision::default())
        );
        table[2].meta[3] = PAIR_MORSE;
        assert_eq!(profile(&table), None);
        table[2].meta[3] = 0;
        table[2].meta[0] |= PAIR_WCA;
        let possible = PAIR_WCA | PAIR_MORSE;
        assert_eq!(profile(&table), Some((u32::MAX, possible)));
        table = [table[2]; 4];
        assert_eq!(profile(&table), Some((possible, possible)));
        table[0].meta[0] |= PAIR_LENNARD_JONES;
        assert_eq!(profile(&table), None);
        // A metal is specialized together with its window.
        for p in &mut table {
            (p.meta[0], p.meta[3]) = (PAIR_SUTTON_CHEN, PAIR_SUTTON_CHEN);
        }
        assert_eq!(profile(&table), Some((PAIR_SUTTON_CHEN, PAIR_SUTTON_CHEN)));
        assert!(Terms::for_table(&table, PairPrecision::default()).is_some_and(|t| t.switched));
    }
}
