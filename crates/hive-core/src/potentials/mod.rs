mod coulomb;
mod dispatch;
mod external;
mod magnetic;
mod metal;
mod pair_cache;
mod pairwise;
mod rng;
mod scalar;
mod three_body;

pub use coulomb::coulomb;
#[cfg(test)]
pub(crate) use coulomb::{coulomb_real, coulomb_shift_real};
#[cfg(test)]
pub(crate) use dispatch::switch_real;
pub(crate) use dispatch::{eval_lj_entry_real, eval_radial_entry_real};
pub use dispatch::{eval_pairwise_entry, eval_pairwise_entry_cached};
pub use external::{eval_individual_forces, eval_soft_wall_forces};
pub(crate) use external::{eval_individual_forces_real, eval_soft_wall_forces_real};
pub(crate) use magnetic::rotate_drift;
pub(crate) use metal::{
    embedding_energy, embedding_energy_real, embedding_slope, embedding_slope_real, metal_density,
    metal_density_real,
};
pub(crate) use pair_cache::PairInvariantsReal;
pub use pair_cache::{eval_pairwise_r2_fast, CachedPairInvariants, PairCutoff, TWO_POW_1_6};
pub(crate) use pairwise::coordination_order;
pub use pairwise::{
    buckingham, gaussian, harmonic, lennard_jones, mie, mie_validated_norm, mie_with_norm, morse,
    shifted_force_lj, shifted_force_lj_with_cut, tersoff_b_ij, tersoff_cutoff, tersoff_simple,
    tersoff_simple_with_b_ij, wca, yukawa, yukawa_v_shift, yukawa_with_shift, TersoffSimpleParams,
};
#[cfg(test)]
pub(crate) use pairwise::{
    buckingham_real, gaussian_real, harmonic_real, lennard_jones_real, mie_validated_norm_real,
    mie_with_norm_real, morse_real, shifted_force_lj_with_cut_real, wca_real, yukawa_v_shift_real,
    yukawa_with_shift_real,
};
pub(crate) use rng::rand_normal3_real;
pub use rng::{derive_rng_seed, pcg_hash, rand_f32, rand_normal2, rand_normal3, step_rng_key};
pub(crate) use scalar::{Real, Vec3Real};
pub use three_body::{
    stillinger_weber_three_body, stillinger_weber_three_body_precomputed,
    stillinger_weber_two_body, StillingerWeberThreeBodyParams, StillingerWeberTwoBodyParams,
    SwPrecomputedPair,
};

/// Shared numeric guard constants mirrored in `crates/hive-gpu/src/shaders/common_physics.wgsl`.
pub const R_SAFE_MIN: f32 = 1e-4;
pub const SIGMA_RATIO_MAX: f32 = 20.0;
pub const MIE_RATIO_MIN: f32 = 1e-6;
pub const EXP_CLAMP_MIN: f32 = -60.0;
pub const EXP_CLAMP_MAX: f32 = 60.0;
pub const EXP_REPULSIVE_MAX: f32 = 30.0;
pub const TERSOFF_BZ_MIN: f32 = 1e-12;
pub const SW_S_MIN: f32 = 1e-4;
pub const SW_DENOM_EPS: f32 = -1e-3;
pub const SOFT_WALL_CLAMP_EPS: f32 = 1e-4;
pub const BUCKINGHAM_R6_MIN: f32 = 1e-18;

#[cfg(test)]
mod parity_tests;
#[cfg(test)]
#[path = "../potentials_tests.rs"]
mod tests;
