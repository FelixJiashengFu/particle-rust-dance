// Pure Rust bitflag definitions shared between `hive-core`, `hive-gpu/build.rs`, and WGSL shaders.
// Keep this file dependency-free so `hive-gpu/build.rs` can include it directly without making
// `hive-core` a build-dependency.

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
