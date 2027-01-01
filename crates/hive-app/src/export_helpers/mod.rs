mod cli_params;
mod fanout;
pub mod mixing;
pub(crate) mod paths;
pub mod selection;
mod studio_adapters;
mod writers;

pub use cli_params::{resolve_analytics_params, resolve_materials_options};
pub use fanout::{ExportFanoutInput, ExportTargets, PrecomputedExportObservables};
pub use mixing::{resolve_and_save_materials_csv, MixingExportSnapshot};
#[cfg(test)]
pub use studio_adapters::build_studio_export_bundle;
pub use studio_adapters::{
    export_config_from_ui, provenance_from_studio, selection_indices_for_snapshot,
    selection_provenance_from_studio,
};
pub use writers::{
    save_clusters_csv, save_density_profile_csv, save_materials_csv, save_msd_csv,
    save_order_history_csv, save_rdf_csv, save_structure_factor_csv_with_pairs, save_thermo_csv,
    save_trajectory_xyz, save_velocity_csv, save_xyz,
};

/// Application version string recorded in `RunProvenance`.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Share of the history treated as equilibration in exported statistics.
pub const EXPORT_DISCARD: f64 = 0.2;
/// Share of the MSD time span skipped before fitting the diffusive slope.
pub const EXPORT_MSD_FIT_SKIP: f64 = 0.3;

#[cfg(test)]
mod tests;
