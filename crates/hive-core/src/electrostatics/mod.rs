//! Coulomb interactions between the charges of the particles.
//!
//! The pair energy is `k_e·q_i·q_j/r`, in three dimensions and also in 2D mode. A 2D system is a
//! layer of ordinary charges that are confined to a plane, not a world with logarithmic
//! interactions. The Ewald sum of such a layer has a reciprocal kernel of its own.
//!
//! Three methods are available:
//! - `ewald` sums over all periodic images (Ewald, Ann. Phys. 369, 253, 1921,
//!   <https://doi.org/10.1002/andp.19213690304>). See [`EwaldPlan`].
//! - `reactionField` replaces everything beyond the cutoff by a dielectric (Barker and Watts,
//!   Mol. Phys. 26, 789, 1973, <https://doi.org/10.1080/00268977300102101>).
//! - `dampedShiftedForce` neutralizes the cutoff sphere and shifts the force to zero (Fennell and
//!   Gezelter, J. Chem. Phys. 124, 234104, 2006, <https://doi.org/10.1063/1.2206581>).

mod ewald;
mod special;

use std::f64::consts::PI;

pub use ewald::{ErrorEstimate, EwaldPlan, Row, WaveTable, MAX_WAVE_VECTORS};
pub use special::erfc;

use crate::config::{Electrostatics, ElectrostaticsMethod, SimulationConfig};

/// `α·cutoff` of the damped shifted force without a setting. In thermally displaced rock salt and a
/// planar salt (cutoffs of 3.4 to 5.9 ion distances) the force error against the Ewald sum is
/// lowest near 1. The value 1.5 adds a tenth to it and lowers the error of the virial by 30 to 70 %.
pub(crate) const DEFAULT_DAMPING: f64 = 1.5;

const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// `erfc(αr)/r` and its negative derivative.
pub(crate) fn damped_coulomb(alpha: f64, r: f64) -> (f64, f64) {
    let potential = erfc(alpha * r) / r;
    let gauss = TWO_OVER_SQRT_PI * alpha * (-(alpha * r).powi(2)).exp();
    (potential, (potential + gauss) / r)
}

impl Electrostatics {
    /// `2·k_rf·r_c³ = 2(ε − 1)/(2ε + 1)`, which is one for a conducting surrounding.
    fn reaction_strength(&self) -> f64 {
        match self.dielectric {
            Some(e) if e.is_finite() => {
                let e = f64::from(e);
                2.0 * (e - 1.0) / (2.0 * e + 1.0)
            }
            _ => 1.0,
        }
    }

    /// `[k_e, α, cutoff, w]` for the pair kernels, to be multiplied by `q_i·q_j` in the first lane.
    ///
    /// `w` tells the methods apart. A positive value is the force between unit charges at the
    /// cutoff that the damped shifted force subtracts. Otherwise the pair belongs to an Ewald sum
    /// if `α` is positive, and to a reaction field with `2·k_rf = −w` if `α` is zero.
    pub(crate) fn pair_lanes(&self, alpha: f64) -> [f64; 4] {
        let rc = f64::from(self.cutoff);
        let w = match self.method {
            ElectrostaticsMethod::Ewald => 0.0,
            ElectrostaticsMethod::ReactionField => -self.reaction_strength() / rc.powi(3),
            ElectrostaticsMethod::DampedShiftedForce => damped_coulomb(alpha, rc).1,
        };
        [f64::from(self.constant), alpha, rc, w]
    }

    /// Energy of a unit charge with the neutralizing charge that its method places around it.
    ///
    /// It has no force and no virial. Without it the energies of different cutoffs, methods and
    /// species could not be compared. For the damped shifted force it contains the linear term
    /// (Elvira and MacDowell, J. Chem. Phys. 141, 164108, 2014,
    /// <https://doi.org/10.1063/1.4898147>). An Ewald sum has it in its [`WaveTable`], because it
    /// depends on the box there.
    fn self_energy(&self, alpha: f64) -> f64 {
        let rc = f64::from(self.cutoff);
        let energy = match self.method {
            ElectrostaticsMethod::Ewald => 0.0,
            ElectrostaticsMethod::ReactionField => {
                0.5 * (1.0 + 0.5 * self.reaction_strength()) / rc
            }
            ElectrostaticsMethod::DampedShiftedForce => {
                let (potential, force) = damped_coulomb(alpha, rc);
                0.5 * (potential + rc * force) + alpha / PI.sqrt()
            }
        };
        -f64::from(self.constant) * energy
    }
}

impl SimulationConfig {
    /// `α` of the pair term. An engine replaces it by that of its [`EwaldPlan`], which can stem
    /// from an earlier box.
    pub(crate) fn damping(&self, e: &Electrostatics) -> f64 {
        match e.method {
            ElectrostaticsMethod::Ewald => EwaldPlan::alpha_for(self, e),
            ElectrostaticsMethod::ReactionField => 0.0,
            ElectrostaticsMethod::DampedShiftedForce => e.shifted_force_damping(),
        }
    }

    /// Energy of a particle of every species with its own neutralizing charge, for the methods
    /// with a cutoff.
    pub fn electrostatic_self_energies(&self) -> Vec<f64> {
        let unit = self
            .electrostatics
            .as_ref()
            .map_or(0.0, |e| e.self_energy(self.damping(e)));
        let charges = self.particles.iter().map(|s| f64::from(s.def.charge));
        charges.map(|q| unit * q * q).collect()
    }
}

/// Tells that the box has grown out of the wave vectors chosen at the start.
pub fn outgrown_message(plan: &EwaldPlan, edges: [f32; 3]) -> String {
    format!(
        "The box has grown to {edges:?}, and the wave vectors of the Ewald sum were chosen for a smaller one. The estimated relative force error is now {:.1e}. Start again from this box, or set electrostatics.kmax.",
        plan.error_in(edges).total()
    )
}

/// Number of particles of every species at the start, or `None` if the settings are invalid.
fn species_counts(config: &SimulationConfig) -> Option<Vec<usize>> {
    let count = config.simulation.count as usize;
    if let Some(basis) = config.cell_species().ok()? {
        let mut counts = vec![0; config.particles.len()];
        for (site, &species) in basis.iter().enumerate() {
            counts[species as usize] += (count + basis.len() - 1 - site) / basis.len();
        }
        return Some(counts);
    }
    crate::init::species_counts(config).ok()
}

/// Net charge and number of charged particles at the start.
pub fn initial_charge(config: &SimulationConfig) -> Option<(f64, usize)> {
    let counts = species_counts(config)?;
    let mut net = 0.0;
    let mut ions = 0;
    for (species, count) in config.particles.iter().zip(counts) {
        let charge = f64::from(species.def.charge);
        net += charge * count as f64;
        if charge != 0.0 {
            ions += count;
        }
    }
    Some((net, ions))
}
