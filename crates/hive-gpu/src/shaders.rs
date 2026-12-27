//! Composed WGSL shader sources generated at build time by `crates/hive-gpu/build.rs`.
//!
//! All compute, render, glass, and utility shaders (plus the shared physics header) are included from `OUT_DIR/shaders/` so
//! runtime startup incurs zero parsing or string-composition overhead.

pub const BACKGROUND: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/background.wgsl"));
pub const BLIT: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/blit.wgsl"));
pub const BONDS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/bonds.wgsl"));
pub const COMMON_PHYSICS: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/common_physics.wgsl"));
pub const COLOR_AND_BONDS: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/color_and_bonds.wgsl"));
pub const EXTRACT_BONDS: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/extract_bonds.wgsl"));
pub const FIRE: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/fire.wgsl"));
pub const FORCES_AND_STEP: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/forces_and_step.wgsl"));
pub const GLASS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/glass.wgsl"));
pub const GLASS_DOWNSAMPLE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/glass_downsample.wgsl"));
pub const IMPOSTOR_SPHERE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/impostor_sphere.wgsl"));
pub const KSPACE: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/kspace.wgsl"));
pub const LINES: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/lines.wgsl"));
pub const LIST_DENSITY: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_density.wgsl"));
pub const LIST_DRIFT: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_drift.wgsl"));
pub const LIST_FIRE: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_fire.wgsl"));
pub const LIST_FORCES: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_forces.wgsl"));
pub const LIST_ROWS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_rows.wgsl"));
pub const LIST_SORT: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_sort.wgsl"));
pub const LIST_TOTALS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/list_totals.wgsl"));
pub const LOCAL_COUNT: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/local_count.wgsl"));
pub const PICK_PARTICLE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/pick_particle.wgsl"));
pub const PREFIX_SUM: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/prefix_sum.wgsl"));
pub const PROGRESS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/progress.wgsl"));
pub const REACTIONS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/reactions.wgsl"));
pub const REDUCE_STATS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/reduce_stats.wgsl"));
pub const SPATIAL_HASH: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/spatial_hash.wgsl"));
pub const STRESS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/stress.wgsl"));
pub const SW_THREE_BODY: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/sw_three_body.wgsl"));
pub const TRAILS: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/trails.wgsl"));
pub const TRAIL_UPDATE: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/trail_update.wgsl"));
pub const VELOCITY_RESCALE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/shaders/velocity_rescale.wgsl"));
pub const VERLET_HALF: &str = include_str!(concat!(env!("OUT_DIR"), "/shaders/verlet_half.wgsl"));

/// All composed top-level WGSL shaders paired with their canonical file names.
pub const ALL: &[(&str, &str)] = &[
    ("background.wgsl", BACKGROUND),
    ("blit.wgsl", BLIT),
    ("bonds.wgsl", BONDS),
    ("color_and_bonds.wgsl", COLOR_AND_BONDS),
    ("common_physics.wgsl", COMMON_PHYSICS),
    ("extract_bonds.wgsl", EXTRACT_BONDS),
    ("fire.wgsl", FIRE),
    ("forces_and_step.wgsl", FORCES_AND_STEP),
    ("glass.wgsl", GLASS),
    ("glass_downsample.wgsl", GLASS_DOWNSAMPLE),
    ("impostor_sphere.wgsl", IMPOSTOR_SPHERE),
    ("kspace.wgsl", KSPACE),
    ("lines.wgsl", LINES),
    ("list_density.wgsl", LIST_DENSITY),
    ("list_drift.wgsl", LIST_DRIFT),
    ("list_fire.wgsl", LIST_FIRE),
    ("list_forces.wgsl", LIST_FORCES),
    ("list_rows.wgsl", LIST_ROWS),
    ("list_sort.wgsl", LIST_SORT),
    ("list_totals.wgsl", LIST_TOTALS),
    ("local_count.wgsl", LOCAL_COUNT),
    ("pick_particle.wgsl", PICK_PARTICLE),
    ("prefix_sum.wgsl", PREFIX_SUM),
    ("progress.wgsl", PROGRESS),
    ("reactions.wgsl", REACTIONS),
    ("reduce_stats.wgsl", REDUCE_STATS),
    ("spatial_hash.wgsl", SPATIAL_HASH),
    ("stress.wgsl", STRESS),
    ("sw_three_body.wgsl", SW_THREE_BODY),
    ("trail_update.wgsl", TRAIL_UPDATE),
    ("trails.wgsl", TRAILS),
    ("velocity_rescale.wgsl", VELOCITY_RESCALE),
    ("verlet_half.wgsl", VERLET_HALF),
];
