// AUTO-GENERATED from crates/hive-core/src/gpu_flags.rs by compile-studio-cuda.py
// Pairwise interaction bitflags (`PairInteractionGpu::meta[0]`)
static constexpr unsigned int PAIR_LENNARD_JONES = 1u;
static constexpr unsigned int PAIR_MORSE = 2u;
static constexpr unsigned int PAIR_TERSOFF_SIMPLE = 4u;
static constexpr unsigned int PAIR_YUKAWA = 8u;
static constexpr unsigned int PAIR_WCA = 16u;
static constexpr unsigned int PAIR_BUCKINGHAM = 32u;
static constexpr unsigned int PAIR_HARMONIC = 64u;
static constexpr unsigned int PAIR_MIE = 128u;
static constexpr unsigned int PAIR_GAUSSIAN = 256u;
static constexpr unsigned int PAIR_STILLINGER_WEBER = 512u;
static constexpr unsigned int PAIR_COORDINATION = 1024u;
static constexpr unsigned int PAIR_COULOMB = 2048u;
static constexpr unsigned int PAIR_SUTTON_CHEN = 4096u;
// Individual force bitflags (`SpeciesGpu::convert_meta[1]`)
static constexpr unsigned int INDIV_GRAVITY = 1u;
static constexpr unsigned int INDIV_ELECTRIC = 2u;
static constexpr unsigned int INDIV_MAGNETIC = 4u;
static constexpr unsigned int INDIV_VORTEX = 8u;
static constexpr unsigned int INDIV_HARMONIC_TRAP = 16u;
// Coordination modes (`SimUniformsGpu::flags[2]` bits 0..1)
static constexpr unsigned int COORD_MODE_NONE = 0u;
static constexpr unsigned int COORD_MODE_SIMPLE = 1u;
static constexpr unsigned int COORD_MODE_CONSERVATIVE = 2u;
static constexpr unsigned int COORD_MODE_MASK = 3u;
// Simulation mode bitflags (`SimUniformsGpu::flags[2]`)
static constexpr unsigned int SIM_FLAG_COMPENSATED_DRIFT = 4u;
static constexpr unsigned int SIM_FLAG_MAGNETIC_ROTATION = 8u;
