// Pure Rust bitflag definitions shared between `hive-core`, `hive-gpu/build.rs`, WGSL shaders,
// and CUDA kernels. Keep this file dependency-free so `hive-gpu/build.rs` can include it directly
// without making `hive-core` a build-dependency.

// Bitflags for `PairInteractionGpu::meta[0]`
pub const PAIR_LENNARD_JONES: u32 = 1 << 0;
pub const PAIR_MORSE: u32 = 1 << 1;
pub const PAIR_TERSOFF_SIMPLE: u32 = 1 << 2;
pub const PAIR_YUKAWA: u32 = 1 << 3;
pub const PAIR_WCA: u32 = 1 << 4;
pub const PAIR_BUCKINGHAM: u32 = 1 << 5;
pub const PAIR_HARMONIC: u32 = 1 << 6;
pub const PAIR_MIE: u32 = 1 << 7;
pub const PAIR_GAUSSIAN: u32 = 1 << 8;
pub const PAIR_STILLINGER_WEBER: u32 = 1 << 9;
/// Include the response of both atoms' bond energies to their coordination.
pub const PAIR_COORDINATION: u32 = 1 << 10;
/// The pair term of the `electrostatics` block between two charged species.
pub const PAIR_COULOMB: u32 = 1 << 11;
/// Repulsion and electron density of a metal.
pub const PAIR_SUTTON_CHEN: u32 = 1 << 12;

// Bitflags for `SpeciesGpu::convert_meta[1]`
pub const INDIV_GRAVITY: u32 = 1 << 0;
pub const INDIV_ELECTRIC: u32 = 1 << 1;
pub const INDIV_MAGNETIC: u32 = 1 << 2;
pub const INDIV_VORTEX: u32 = 1 << 3;
pub const INDIV_HARMONIC_TRAP: u32 = 1 << 4;

// Pipeline specialization bitflags for WGSL `override PAIR_PRECISION: u32`
pub const PAIR_PRECISION_IMAGES: u32 = 1 << 0;
pub const PAIR_PRECISION_COORDINATION: u32 = 1 << 1;
pub const PAIR_PRECISION_CHARGES: u32 = 1 << 2;
pub const PAIR_PRECISION_RECIPROCAL: u32 = 1 << 3;
pub const PAIR_PRECISION_METALS: u32 = 1 << 4;
pub const PAIR_PRECISION_ALL: u32 = PAIR_PRECISION_IMAGES
    | PAIR_PRECISION_COORDINATION
    | PAIR_PRECISION_CHARGES
    | PAIR_PRECISION_RECIPROCAL
    | PAIR_PRECISION_METALS;

// Coordination mode values stored in `SimUniformsGpu::flags[2]` bits 0..1
pub const COORD_MODE_NONE: u32 = 0;
pub const COORD_MODE_SIMPLE: u32 = 1;
pub const COORD_MODE_CONSERVATIVE: u32 = 2;
pub const COORD_MODE_MASK: u32 = 3;

// Simulation mode bitflags stored in `SimUniformsGpu::flags[2]`
pub const SIM_FLAG_COMPENSATED_DRIFT: u32 = 1 << 2;
pub const SIM_FLAG_MAGNETIC_ROTATION: u32 = 1 << 3;

pub const PAIR_FLAG_TABLE: &[(&str, u32)] = &[
    ("PAIR_LENNARD_JONES", PAIR_LENNARD_JONES),
    ("PAIR_MORSE", PAIR_MORSE),
    ("PAIR_TERSOFF_SIMPLE", PAIR_TERSOFF_SIMPLE),
    ("PAIR_YUKAWA", PAIR_YUKAWA),
    ("PAIR_WCA", PAIR_WCA),
    ("PAIR_BUCKINGHAM", PAIR_BUCKINGHAM),
    ("PAIR_HARMONIC", PAIR_HARMONIC),
    ("PAIR_MIE", PAIR_MIE),
    ("PAIR_GAUSSIAN", PAIR_GAUSSIAN),
    ("PAIR_STILLINGER_WEBER", PAIR_STILLINGER_WEBER),
    ("PAIR_COORDINATION", PAIR_COORDINATION),
    ("PAIR_COULOMB", PAIR_COULOMB),
    ("PAIR_SUTTON_CHEN", PAIR_SUTTON_CHEN),
];

pub const INDIV_FLAG_TABLE: &[(&str, u32)] = &[
    ("INDIV_GRAVITY", INDIV_GRAVITY),
    ("INDIV_ELECTRIC", INDIV_ELECTRIC),
    ("INDIV_MAGNETIC", INDIV_MAGNETIC),
    ("INDIV_VORTEX", INDIV_VORTEX),
    ("INDIV_HARMONIC_TRAP", INDIV_HARMONIC_TRAP),
];

pub const PAIR_PRECISION_FLAG_TABLE: &[(&str, u32)] = &[
    ("PAIR_PRECISION_IMAGES", PAIR_PRECISION_IMAGES),
    ("PAIR_PRECISION_COORDINATION", PAIR_PRECISION_COORDINATION),
    ("PAIR_PRECISION_CHARGES", PAIR_PRECISION_CHARGES),
    ("PAIR_PRECISION_RECIPROCAL", PAIR_PRECISION_RECIPROCAL),
    ("PAIR_PRECISION_METALS", PAIR_PRECISION_METALS),
    ("PAIR_PRECISION_ALL", PAIR_PRECISION_ALL),
];

pub const COORD_MODE_TABLE: &[(&str, u32)] = &[
    ("COORD_MODE_NONE", COORD_MODE_NONE),
    ("COORD_MODE_SIMPLE", COORD_MODE_SIMPLE),
    ("COORD_MODE_CONSERVATIVE", COORD_MODE_CONSERVATIVE),
    ("COORD_MODE_MASK", COORD_MODE_MASK),
];

pub const SIM_FLAG_TABLE: &[(&str, u32)] = &[
    ("SIM_FLAG_COMPENSATED_DRIFT", SIM_FLAG_COMPENSATED_DRIFT),
    ("SIM_FLAG_MAGNETIC_ROTATION", SIM_FLAG_MAGNETIC_ROTATION),
];
