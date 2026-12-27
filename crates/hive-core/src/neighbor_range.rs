//! Lengths behind a stored neighbor list, shared by the CPU and the GPU engine.
#![forbid(unsafe_code)]

use crate::barostat::interaction_range;
use crate::config::{BoundaryMode, SimulationConfig};
use crate::gpu_types::{
    PairInteractionGpu, PAIR_BUCKINGHAM, PAIR_COULOMB, PAIR_GAUSSIAN, PAIR_HARMONIC,
    PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_SUTTON_CHEN, PAIR_WCA, PAIR_YUKAWA,
};
use crate::potentials::{eval_individual_forces, eval_soft_wall_forces, PairCutoff};
use crate::ParticleSnapshot;
use glam::Vec3;

/// Largest force of one potential in units of the ordinary forces of the model. The integers that
/// add up the forces hold a fixed number of digits below their largest term, and more room at the
/// top would take digits from the ordinary forces. Only overlapping particles get this far.
const FORCE_RANGE: f64 = (1u64 << 18) as f64;

/// Lengths that follow from the configuration and the pair table.
#[derive(Clone, Debug, PartialEq)]
pub struct NeighborRange {
    pub skin: f32,
    /// Longest cutoff.
    pub range: f32,
    pub species: usize,
    /// Squared list radius of every pair of species, zero without an interaction.
    pub radius_sq: Vec<f32>,
    /// Largest force of one potential between two particles: `maxForce`, or less if that is far
    /// beyond the forces of the model.
    pub force_cap: f32,
}

/// Size of the forces between neighbors in a model with the potentials of `entry`. Infinite for a
/// potential that is not listed here.
fn ordinary_force(entry: &PairInteractionGpu) -> f64 {
    let PairCutoff::Finite(cutoff) = PairCutoff::from_entry(entry) else {
        return 0.0;
    };
    let cutoff = f64::from(cutoff);
    let [lj_sigma, lj_epsilon, wca_sigma, wca_epsilon] = entry.lj_wca.map(f64::from);
    let [depth, steepness, ..] = entry.morse.map(f64::from);
    let [yukawa, kappa, _, spring] = entry.yukawa_harm.map(f64::from);
    let [mie_sigma, mie_epsilon, mie_n, _] = entry.mie_gauss.map(f64::from);
    let [buck_a, buck_b, buck_c, _] = entry.buckingham.map(f64::from);
    let [height, width, ..] = entry.gaussian.map(f64::from);
    let charges = f64::from(entry.coulomb[0]);
    let [metal, lattice, n, _] = entry.tersoff_a.map(f64::from);
    let middle = 0.5 * cutoff;
    let terms = [
        (PAIR_LENNARD_JONES, 24.0 * lj_epsilon / lj_sigma),
        (PAIR_WCA, 24.0 * wca_epsilon / wca_sigma),
        (PAIR_MIE, 2.0 * mie_n * mie_epsilon / mie_sigma),
        (PAIR_MORSE, 2.0 * depth * steepness),
        (PAIR_YUKAWA, yukawa * kappa.max(1.0 / cutoff).powi(2)),
        // Without the damping, which an Ewald sum may choose for the box of the moment.
        (PAIR_COULOMB, charges / cutoff.powi(2)),
        (PAIR_HARMONIC, spring * cutoff),
        (PAIR_GAUSSIAN, height / width),
        // Half way to a long cutoff the exponential can be far below the forces between neighbors.
        // The lower bound keeps the cap at `A * B` or above, which the exponential never exceeds.
        (
            PAIR_BUCKINGHAM,
            (buck_a * buck_b).abs() * (-buck_b * middle).exp().max(1.0 / FORCE_RANGE)
                + (6.0 * buck_c / middle.powi(7)).abs(),
        ),
        // The neighbors of an fcc crystal are at a/sqrt(2).
        (
            PAIR_SUTTON_CHEN,
            n * metal / lattice * 2.0f64.powf(0.5 * (n + 1.0)),
        ),
    ];
    let known = terms.iter().fold(0, |flags, (flag, _)| flags | flag);
    if entry.meta[0] & !known != 0 {
        return f64::INFINITY;
    }
    let active = terms.iter().filter(|(flag, _)| entry.meta[0] & flag != 0);
    active.map(|(_, force)| force.abs()).sum()
}

fn force_cap(max_force: f32, pair_table: &[PairInteractionGpu]) -> f32 {
    let max_force = max_force.max(1e-3);
    let ordinary = pair_table.iter().map(ordinary_force).fold(0.0, f64::max);
    if ordinary > 0.0 {
        max_force.min((FORCE_RANGE * ordinary).clamp(1e-30, 1e36) as f32)
    } else {
        max_force
    }
}

/// Largest force of a single potential, if a neighbor list caps it below `maxForce`.
pub fn list_force_cap(config: &SimulationConfig) -> Option<f32> {
    let max_force = config.simulation.max_force.max(1e-3);
    if !config.simulation.uses_neighbor_list() {
        return None;
    }
    // The engines refuse a configuration without a table.
    let table = config.try_to_gpu_pair_table().ok()?;
    Some(force_cap(max_force, &table)).filter(|cap| *cap < max_force)
}

/// Forces from which the particles of `frame` can be held at a cap: `maxForce`, or the cap of a
/// neighbor list on top of what walls and fields do to the particle, which only `maxForce` limits.
pub fn force_limits(config: &SimulationConfig, frame: &ParticleSnapshot) -> Vec<f32> {
    let s = &config.simulation;
    let max_force = s.max_force.max(1e-3);
    let Some(cap) = list_force_cap(config) else {
        return vec![max_force; frame.len()];
    };
    let species = config.to_gpu_species();
    let outer_force = |i: usize| {
        let at = |values: &[[f32; 3]]| Vec3::from(values.get(i).copied().unwrap_or_default());
        let (pos, vel) = (at(&frame.positions), at(&frame.velocities));
        let mut force = Vec3::ZERO;
        let kind = frame.types.get(i).copied().unwrap_or(u32::MAX);
        if let Some(kind) = species.get(kind as usize) {
            force += eval_individual_forces(kind, pos, vel, frame.is_3d).1;
            force += kind.rotation_field().map_or(Vec3::ZERO, |b| vel.cross(b));
        }
        if frame.boundary == BoundaryMode::SoftWall {
            let (sigma, epsilon) = (s.wall_sigma, s.wall_epsilon);
            let (edges, is_3d) = (frame.box_size, frame.is_3d);
            force += eval_soft_wall_forces(pos, edges, is_3d, sigma, epsilon, max_force).1;
        }
        force.length()
    };
    (0..frame.len())
        .map(|i| max_force.min(cap + outer_force(i)))
        .collect()
}

impl NeighborRange {
    /// The lengths for `config`, or `None` if it does not ask for a list. Refuses models whose
    /// forces cannot come from a list of pairs.
    pub fn for_config(
        config: &SimulationConfig,
        pair_table: &[PairInteractionGpu],
    ) -> anyhow::Result<Option<Self>> {
        let s = &config.simulation;
        if !s.uses_neighbor_list() {
            return Ok(None);
        }
        anyhow::ensure!(
            !config.has_stillinger_weber() && !config.requires_local_count(),
            "simulation.neighborSkin does not support three-body or bond-order potentials"
        );
        let range = match interaction_range(pair_table) {
            PairCutoff::Unbounded => {
                anyhow::bail!("simulation.neighborSkin needs a finite cutoff on every interaction")
            }
            PairCutoff::Finite(range) => range,
            PairCutoff::Empty => 0.0,
        };
        anyhow::ensure!(
            range <= s.min_grid_size,
            "simulation.neighborSkin needs minGridSize of at least the longest interaction range ({range})"
        );
        let radius_sq = pair_table
            .iter()
            .map(|entry| match PairCutoff::from_entry(entry) {
                PairCutoff::Finite(cutoff) => {
                    let radius = cutoff + s.neighbor_skin;
                    (radius * radius).next_up()
                }
                PairCutoff::Empty | PairCutoff::Unbounded => 0.0,
            })
            .collect();
        Ok(Some(Self {
            skin: s.neighbor_skin,
            range,
            species: config.particles.len(),
            radius_sq,
            force_cap: force_cap(s.max_force, pair_table),
        }))
    }
}
