//! Sizes and units of the stored neighbor list, computed without a device.

use bytemuck::{Pod, Zeroable};
use hive_core::neighbor_range::NeighborRange;
use hive_core::potentials::{eval_pairwise_entry, PairCutoff};
use hive_core::{PairInteractionGpu, SimulationConfig};

/// Rows of this many particles are interleaved; `ROW_STRIDE` in `common/list_types.wgsl`.
const ROW_STRIDE: u64 = 64;
/// Digits of a sum have this many bits; `DIGIT_BITS` in `common/exact_sums.wgsl`.
const DIGIT_BITS: i32 = 22;
/// The largest pair term is this power of two units; `LARGEST_TERM` in `common/exact_sums.wgsl`.
const TERM_BITS: i32 = 18;
/// Largest rounding step of a pair energy relative to a typical one. The sum over some eighty
/// neighbors is then nearly as good as single precision can store it.
const COARSEST_STEP: f32 = 1.0 / 65_536.0;
const MIB: f64 = (1u64 << 20) as f64;
/// Rows that fit an even fluid grow at most to this size, or to `GROWN_ROW` neighbors each.
const GROWN_BYTES: u64 = 512 << 20;
const GROWN_ROW: u32 = 255;

/// `ListParams` of `common/list_types.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct ListParamsGpu {
    /// `[neighbors that fit in a row, first slope in the seeds, 0, 0]`
    pub shape: [u32; 4],
    /// `[skin, longest cutoff, largest force of one potential, largest force of a particle]`
    pub reach: [f32; 4],
    /// `[units per force, force per unit, units per energy, energy per unit]`
    pub units: [f32; 4],
}

/// Smallest `b` with `x <= 2^b`.
fn bits(x: f32) -> i32 {
    f64::from(x).log2().ceil() as i32
}

fn units(range: &NeighborRange, table: &[PairInteractionGpu]) -> [f32; 4] {
    // Every radial potential of a pair is capped on its own.
    let potentials = table.iter().map(|pair| pair.meta[0].count_ones()).max();
    let force = range.force_cap.clamp(1e-15, 1e15) * potentials.unwrap_or(0).max(1) as f32;
    let force_unit = 2.0f32.powi(bits(force) - TERM_BITS);
    // Larger energies come only from overlapping particles, whose force is capped as well.
    let energy_unit = 2.0f32.powi(bits(force) + bits(range.range.max(1.0)) - TERM_BITS);
    [1.0 / force_unit, force_unit, 1.0 / energy_unit, energy_unit]
}

/// Mean size of the pair energy in the outer half of the range, where most neighbors are, for the
/// strongest interaction of the table.
fn typical_energy(table: &[PairInteractionGpu], force_cap: f32) -> f32 {
    const SAMPLES: u8 = 16;
    let mean = |entry: &PairInteractionGpu| {
        let PairCutoff::Finite(cutoff) = PairCutoff::from_entry(entry) else {
            return 0.0;
        };
        let energy = |k: u8| {
            let r = cutoff * (0.5 + 0.5 * (f32::from(k) + 0.5) / f32::from(SAMPLES));
            eval_pairwise_entry(entry, r, 0.0, force_cap).0.abs()
        };
        (0..SAMPLES).map(energy).sum::<f32>() / f32::from(SAMPLES)
    };
    table.iter().map(mean).fold(0.0, f32::max)
}

/// Neighbors per particle in a fluid that fills the box evenly.
fn mean_neighbors(config: &SimulationConfig, range: &NeighborRange, particles: usize) -> f64 {
    let s = &config.simulation;
    let radius = f64::from(range.range + range.skin);
    let ball = if s.three_dimensions {
        4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)
    } else {
        std::f64::consts::PI * radius.powi(2)
    };
    particles as f64 * (ball / s.size.volume_f64(s.three_dimensions).max(1e-9)).min(1.0)
}

/// How many neighbors fit in a row, and what that takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowPlan {
    pub(crate) particle_cap: usize,
    pub(crate) capacity: u32,
}

impl RowPlan {
    /// Room for an even fluid with some slack. Particles with more neighbors than that still get
    /// all their forces, only more slowly, and the engine then makes the rows longer.
    pub(crate) fn new(
        config: &SimulationConfig,
        range: &NeighborRange,
        particles: usize,
        particle_cap: usize,
        limits: &wgpu::Limits,
    ) -> anyhow::Result<Self> {
        let mean = mean_neighbors(config, range, particles);
        let wanted = Self::rounded(particle_cap, (1.2 * mean + 12.0) as u32);
        let fitting = Self::largest(particle_cap, limits);
        if f64::from(fitting) < mean.min(f64::from(wanted.capacity)) {
            let row = |capacity| Self { capacity, ..wanted }.bytes() as f64 / MIB;
            anyhow::bail!(
                "simulation.neighborSkin: the lists of {particle_cap} particles with about {mean:.0} neighbors each need {:.0} MiB in one buffer, and this GPU allows {:.0} MiB. Choose a shorter skin, or 0 to search the cells in every step",
                row(wanted.capacity),
                Self::limit(limits) as f64 / MIB,
            );
        }
        Ok(Self {
            capacity: wanted.capacity.min(fitting),
            ..wanted
        })
    }

    /// Whole cache lines, with the word that holds the length.
    pub(crate) fn rounded(particle_cap: usize, neighbors: u32) -> Self {
        Self {
            particle_cap: particle_cap.max(1),
            capacity: (neighbors.max(1) + 1).next_multiple_of(8) - 1,
        }
    }

    fn limit(limits: &wgpu::Limits) -> u64 {
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    }

    /// Most neighbors per row that the device has room for.
    pub(crate) fn largest(particle_cap: usize, limits: &wgpu::Limits) -> u32 {
        Self::fitting(particle_cap, Self::limit(limits))
    }

    fn fitting(particle_cap: usize, bytes: u64) -> u32 {
        // The shaders count words in 32 bits.
        let words = (bytes / 4).min(u64::from(u32::MAX));
        let per_row = words / (particle_cap.max(1) as u64).next_multiple_of(ROW_STRIDE);
        u32::try_from(per_row.saturating_sub(1)).unwrap_or(u32::MAX)
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.particle_cap as u64).next_multiple_of(ROW_STRIDE) * (u64::from(self.capacity) + 1) * 4
    }
}

/// Everything the shaders need to know about the list besides the particles.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ListPlan {
    pub(crate) rows: RowPlan,
    range: NeighborRange,
    units: [f32; 4],
    /// Whether passes before the force pass leave something for it, see `common/list_types.wgsl`.
    seeded: bool,
    max_force: f32,
    /// Whether energies and virials need the third digit of `common/exact_sums.wgsl`.
    pub(crate) fine_scalars: bool,
}

impl ListPlan {
    pub(crate) fn new(
        config: &SimulationConfig,
        range: NeighborRange,
        table: &[PairInteractionGpu],
        rows: RowPlan,
    ) -> Self {
        let units = units(&range, table);
        let step = units[3] * 2.0f32.powi(-DIGIT_BITS);
        Self {
            rows,
            units,
            fine_scalars: step > COARSEST_STEP * typical_energy(table, range.force_cap),
            seeded: config.has_sutton_chen() || config.electrostatics.is_some(),
            max_force: config.simulation.max_force,
            range,
        }
    }

    /// Neighbors per row up to which the rows may grow. The longest row sets the length for all
    /// particles, so that one dense spot could otherwise take all memory. The particles in it
    /// search the cells instead, with the same result.
    pub(crate) fn longest_grown_row(
        &self,
        config: &SimulationConfig,
        particles: usize,
        limits: &wgpu::Limits,
    ) -> u32 {
        let cap = self.rows.particle_cap;
        let even = RowPlan::new(config, &self.range, particles, cap, limits);
        RowPlan::fitting(cap, GROWN_BYTES)
            .max(GROWN_ROW)
            .max(even.map_or(0, |rows| rows.capacity.saturating_mul(2)))
            .min(RowPlan::largest(cap, limits))
    }

    pub(crate) fn params(&self) -> ListParamsGpu {
        ListParamsGpu {
            shape: [self.rows.capacity, self.first_slope() as u32, 0, 0],
            reach: [
                self.range.skin,
                self.range.range,
                self.range.force_cap,
                self.max_force,
            ],
            units: self.units,
        }
    }

    /// Whether buffers made for `self` also serve `other`.
    pub(crate) fn fits_buffers_of(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.reach_sq().len() == other.reach_sq().len()
            && self.seeded == other.seeded
    }

    pub(crate) fn force_cap(&self) -> f32 {
        self.range.force_cap
    }

    fn first_slope(&self) -> usize {
        4 * self.rows.particle_cap
    }

    /// Four words per particle for the reciprocal part of an Ewald sum and one for the slope.
    pub(crate) fn seed_bytes(&self) -> u64 {
        let words = if self.seeded {
            self.first_slope() + self.rows.particle_cap
        } else {
            0
        };
        words as u64 * 4
    }

    /// Squared list radius of every pair of species. A buffer needs at least one entry.
    pub(crate) fn reach_sq(&self) -> &[f32] {
        if self.range.radius_sq.is_empty() {
            &[0.0]
        } else {
            &self.range.radius_sq
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fluid(count: u32, edge: f32) -> (SimulationConfig, NeighborRange, Vec<PairInteractionGpu>) {
        let cfg = hive_core::parse_yaml_config(&format!(
            "simulation: {{ count: {count}, minGridSize: 2.5, neighborSkin: 0.4, threeDimensions: true, size: {{ width: {edge}, height: {edge}, depth: {edge} }} }}
particles: {{ A: {{ mass: 1.0 }} }}
interactions: {{ lennardJones: {{ A-A: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }} }} }}"
        ))
        .expect("yaml");
        let table = cfg.to_gpu_pair_table();
        let range = NeighborRange::for_config(&cfg, &table).expect("supported");
        (cfg, range.expect("a skin"), table)
    }

    #[test]
    fn rows_have_room_for_the_neighbors_of_an_even_fluid() {
        let (cfg, range, table) = fluid(97_336, 49.552);
        let limits = wgpu::Limits::default();
        let rows = RowPlan::new(&cfg, &range, 97_336, 97_336, &limits).expect("fits");
        // 0.8 * 4/3 pi 2.9^3 = 81.7
        assert_eq!(rows.capacity, 111);
        assert_eq!(rows.bytes(), 97_344 * 112 * 4);
        let params = ListPlan::new(&cfg, range, &table, rows).params();
        assert_eq!(
            (params.shape[0], params.reach[..2].to_vec()),
            (111, vec![0.4, 2.5])
        );
        // One potential capped at 1e5 < 2^17, and energies up to 2^17 * 2^2.
        assert_eq!(params.units, [2.0, 0.5, 0.5, 2.0]);
    }

    #[test]
    fn rows_shrink_to_the_device_and_a_hopeless_list_is_refused() {
        let (cfg, range, _) = fluid(1_000_000, 107.722);
        let limits = |mib: u64| wgpu::Limits {
            max_storage_buffer_binding_size: mib << 20,
            max_buffer_size: 4096 << 20,
            ..wgpu::Limits::default()
        };
        let plan = |mib| RowPlan::new(&cfg, &range, 1_000_000, 1_000_000, &limits(mib));
        assert_eq!(plan(1024).expect("fits").capacity, 111);
        let tight = plan(340).expect("fits without slack");
        assert!((82..111).contains(&tight.capacity) && tight.bytes() <= 340 << 20);
        let refused = plan(128).expect_err("too small").to_string();
        assert!(
            refused.contains("neighborSkin") && refused.contains("128 MiB"),
            "{refused}"
        );
    }

    #[test]
    fn a_dense_spot_does_not_take_all_memory() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 4 << 30,
            max_buffer_size: 4 << 30,
            ..wgpu::Limits::default()
        };
        let longest = |count: u32, edge: f32| {
            let (cfg, range, table) = fluid(count, edge);
            let n = count as usize;
            let rows = RowPlan::new(&cfg, &range, n, n, &limits).expect("fits");
            ListPlan::new(&cfg, range, &table, rows).longest_grown_row(&cfg, n, &limits)
        };
        // 512 MiB, enough for a dense drop in a million particles, twice an even fluid, and what
        // the device allows.
        assert_eq!(longest(97_336, 200.0), 1377);
        assert_eq!(longest(1_000_000, 400.0), 255);
        assert_eq!(longest(1_000_000, 80.0), 510);
        assert_eq!(longest(1_000_000, 50.0), 1072);
    }

    /// The third digit costs time, and a fluid in reduced units does well without it.
    #[test]
    fn small_energies_get_a_finer_unit() {
        let plan = |cfg: &SimulationConfig| {
            let table = cfg.to_gpu_pair_table();
            let range = NeighborRange::for_config(cfg, &table).expect("supported");
            let rows = RowPlan::rounded(cfg.simulation.count as usize, 80);
            ListPlan::new(cfg, range.expect("a skin"), &table, rows).fine_scalars
        };
        let (mut fluid, _, _) = fluid(1000, 11.0);
        assert!(!plan(&fluid));
        fluid.simulation.max_force = 1e7;
        assert!(plan(&fluid));
        let listed = |yaml: &str| {
            let mut cfg = hive_core::parse_yaml_config(yaml).expect("yaml");
            cfg.simulation.neighbor_skin = 0.3;
            cfg
        };
        let copper = include_str!("../../../../tools/examples/metals/copper.yml");
        let salt = include_str!("../../../../tools/examples/molten-salt.yml");
        assert!(plan(&listed(copper)) && !plan(&listed(salt)));
    }

    #[test]
    fn extreme_force_caps_keep_usable_units() {
        let (mut cfg, _, table) = fluid(64, 10.0);
        // The last two are 2^18 times the ordinary force 24.
        for (max_force, unit) in [(0.0, -27), (500.0, -9), (1e5, -1), (1e9, 5), (f32::MAX, 5)] {
            cfg.simulation.max_force = max_force;
            let range = NeighborRange::for_config(&cfg, &table).expect("supported");
            let units = units(&range.expect("a skin"), &table);
            assert_eq!(units[1], 2.0f32.powi(unit), "{max_force}");
            assert!(units.iter().all(|u| u.is_normal() && *u > 0.0));
        }
    }
}
