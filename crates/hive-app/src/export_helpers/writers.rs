use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use hive_analytics::{
    write_clusters_csv, write_density_profile_csv, write_extended_xyz,
    write_extended_xyz_trajectory, write_materials_csv, write_msd_csv, write_order_history_csv,
    write_rdf_csv, write_structure_factor_csv_with_pairs, write_thermo_csv, write_velocity_csv,
    ClusterResult, DensityProfile, MaterialMorphology, MsdPoint, OrderMetrics, RdfResult,
    StructureFactor, ThermoHistory, VelocityHistogram,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

pub fn save_xyz(
    path: &Path,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
    append: bool,
) -> Result<()> {
    write_extended_xyz(path, snapshot, config, order, clusters, append)
}

/// Writes every buffered history frame as one multi-frame Extended XYZ trajectory.
pub fn save_trajectory_xyz(
    path: &Path,
    snapshots: &[impl std::borrow::Borrow<ParticleSnapshot>],
    config: &SimulationConfig,
) -> Result<()> {
    write_extended_xyz_trajectory(path, snapshots, config)
}

pub fn save_thermo_csv(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
) -> Result<()> {
    write_thermo_csv(path, history, species_names)
}

pub fn save_velocity_csv(path: &Path, hist: &VelocityHistogram) -> Result<()> {
    write_velocity_csv(path, hist)
}

pub fn save_rdf_csv(path: &Path, rdf: &RdfResult) -> Result<()> {
    write_rdf_csv(path, rdf)
}

pub fn save_msd_csv(path: &Path, history: &[MsdPoint], species_names: &[String]) -> Result<()> {
    write_msd_csv(path, history, species_names)
}

pub fn save_order_history_csv(path: &Path, history: &[[f64; 2]], is_3d: bool) -> Result<()> {
    write_order_history_csv(path, history, is_3d)
}

pub fn save_clusters_csv(path: &Path, result: &ClusterResult) -> Result<()> {
    write_clusters_csv(path, result)
}

pub fn save_structure_factor_csv_with_pairs(
    path: &Path,
    sq: &StructureFactor,
    pair_sq: &BTreeMap<String, StructureFactor>,
) -> Result<()> {
    write_structure_factor_csv_with_pairs(path, sq, pair_sq)
}

pub fn save_density_profile_csv(path: &Path, profile: &DensityProfile) -> Result<()> {
    write_density_profile_csv(path, profile)
}

pub fn save_materials_csv(path: &Path, morphology: &MaterialMorphology) -> Result<()> {
    write_materials_csv(path, morphology)
}
