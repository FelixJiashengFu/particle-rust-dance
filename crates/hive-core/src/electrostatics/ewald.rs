//! Parameters and tables of the Ewald sum, shared by both engines.
//!
//! `1/r` is split into `erfc(αr)/r`, which the pair kernels evaluate up to the cutoff, and the
//! smooth rest `erf(αr)/r`, which is summed over wave vectors `k = 2πn/L`:
//!
//! `E = k_e/V · [Σ' G(k)·|ρ(k)|² − (B/2)·Q²] − k_e·s · Σ q²`, `ρ(k) = Σ q_j·exp(i k·r_j)`,
//!
//! where `Σ'` takes one vector of each pair `±k`. `B` belongs to the uniform background that
//! neutralizes a net charge `Q`, and `s` removes the interaction of every charge with its own
//! smooth cloud. The kernel depends on the dimension:
//!
//! | | `G(k)` | `B` | `V` |
//! |---|---|---|---|
//! | 3D | `4π/k²·exp(−k²/4α²)` | `π/α²` | volume |
//! | ions in a plane | `2π/k·erfc(k/2α)` | `2√π/α` | area |
//!
//! The planar kernel is that of a doubly periodic layer without thickness (Lindbo and Tornberg,
//! J. Chem. Phys. 136, 164111, 2012, <https://doi.org/10.1063/1.4704177>).
//!
//! The complete sum contains the charge's own cloud with `s = α/√π`. A sum that ends at `k_c`
//! contains less of it, namely `s = α/√π·erf(κ)` in 3D and `s = α·[1/√π − ierfc(κ)]` in a plane,
//! with `κ = k_c/2α`. These are the integrals of `G/2` over the wave vectors that are kept. With
//! the complete `s` instead, energy and pressure would have an error of one sign.
//!
//! `α`, the cutoff and the integers `n` stay the same during a run. The energy is then a fixed
//! function of the positions and of the box, which the acceptance rule of volume moves needs.

use std::f64::consts::PI;

use anyhow::{ensure, Result};

use super::erfc;
use crate::config::{Electrostatics, SimulationConfig};
use crate::gpu_types::{PairInteractionGpu, PAIR_COULOMB};

/// Largest number of stored wave vectors, one of each pair `±k`.
pub const MAX_WAVE_VECTORS: usize = 1 << 18;
/// Largest product of particles and wave vectors. One step at this limit takes about a second on
/// the GPU of a laptop (Apple M2). Operating systems stop graphics work that lasts much longer.
const MAX_PHASES: f64 = 1e10;
/// The smallest `α·cutoff` that is chosen for a loose tolerance.
const MIN_REAL_EXPONENT: f64 = 1.0;
/// Box edges by which a barostat can grow the box before the tolerance is exceeded.
const BAROSTAT_HEADROOM: f64 = 1.05;

/// Consecutive wave vectors that differ in the innermost component only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    /// Components along the two outer axes.
    pub outer: [i32; 2],
    /// First component along the inner axis.
    pub first: i32,
    pub start: usize,
    pub len: usize,
}

/// Expected RMS errors of the force on a particle in units of `k_e·⟨q²⟩·ρ^(2/d)`, the force
/// between two typical charges at the mean spacing `ρ^(−1/d)`.
///
/// For randomly placed charges the neglected terms are uncorrelated and their squares add up.
/// The integral over the pairs beyond the cutoff and the one over the missing wave vectors give
/// the formulas of Kolafa and Perram (Mol. Simul. 9, 351, 1992,
/// <https://doi.org/10.1080/08927029208049126>). The same integrals over a plane give the planar
/// ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorEstimate {
    pub real: f64,
    pub reciprocal: f64,
}

impl ErrorEstimate {
    pub fn total(&self) -> f64 {
        self.real.hypot(self.reciprocal)
    }

    /// `density` counts the charged particles per volume or area.
    pub fn new(dimensions: usize, density: f64, alpha: f64, cutoff: f64, wave_cutoff: f64) -> Self {
        let near = (-(alpha * cutoff).powi(2)).exp();
        let far = (-(0.5 * wave_cutoff / alpha).powi(2)).exp();
        let unit = density.powf(2.0 / dimensions as f64);
        let (real, reciprocal) = if dimensions == 3 {
            (
                2.0 * (density / cutoff).sqrt() * near,
                8.0f64.sqrt() * alpha * (density / wave_cutoff).sqrt() * far,
            )
        } else {
            (
                (2.0 * density).sqrt() / cutoff * near,
                (8.0 * density).sqrt() * alpha * alpha / wave_cutoff * far,
            )
        };
        Self {
            real: real / unit,
            reciprocal: reciprocal / unit,
        }
    }
}

/// Everything about an Ewald sum that stays fixed while particles and box move.
#[derive(Debug, Clone, PartialEq)]
pub struct EwaldPlan {
    settings: Electrostatics,
    dimensions: usize,
    alpha: f64,
    /// Axis of the innermost loop.
    inner: usize,
    /// Integer vectors `n`, one of each pair `±n`, beginning with zero. Those of a [`Row`] are
    /// consecutive.
    vectors: Vec<[i32; 3]>,
    rows: Vec<Row>,
    ions: f64,
    /// `n` along the shortest edge at the cutoff in reciprocal space, not rounded.
    reach: f64,
}

struct Choice {
    dimensions: usize,
    edges: [f64; 3],
    ions: f64,
    alpha: f64,
    wave_cutoff: f64,
}

/// Smallest wave cutoff whose estimated error does not exceed `target`.
fn solve_wave_cutoff(estimate: impl Fn(f64) -> f64, alpha: f64, target: f64) -> f64 {
    let (mut low, mut high) = (0.0, alpha);
    while estimate(high) > target {
        low = high;
        high *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if estimate(mid) > target {
            low = mid;
        } else {
            high = mid;
        }
    }
    high
}

impl Choice {
    fn new(config: &SimulationConfig, e: &Electrostatics) -> Self {
        let s = &config.simulation;
        let dimensions = if s.three_dimensions { 3 } else { 2 };
        let edges = s.size.as_array(s.three_dimensions).map(f64::from);
        let active = &edges[..dimensions];
        let shortest = active.iter().copied().fold(f64::INFINITY, f64::min);
        let ions = super::initial_charge(config)
            .map_or(0, |(_, ions)| ions)
            .max(1) as f64;
        let density = ions / active.iter().product::<f64>();
        let cutoff = f64::from(e.cutoff);
        // Two independent errors of this size make up the tolerance.
        let target = f64::from(e.tolerance) / 2.0f64.sqrt();
        let alpha = e.alpha.map_or_else(
            || {
                let prefactor = ErrorEstimate::new(dimensions, density, 0.0, cutoff, 1.0).real;
                let exponent = (prefactor / target).ln().max(0.0).sqrt();
                exponent.max(MIN_REAL_EXPONENT) / cutoff
            },
            f64::from,
        );
        let wave_cutoff = e.kmax.map_or_else(
            || {
                let headroom = if s.barostat.is_none() {
                    1.0
                } else {
                    BAROSTAT_HEADROOM
                };
                headroom
                    * solve_wave_cutoff(
                        |k| ErrorEstimate::new(dimensions, density, alpha, cutoff, k).reciprocal,
                        alpha,
                        target,
                    )
            },
            |n| 2.0 * PI * f64::from(n) / shortest,
        );
        Self {
            dimensions,
            edges,
            ions,
            // The pair kernels hold single precision.
            alpha: f64::from(alpha as f32),
            // At least the shortest vectors, and all of those at an integer cutoff.
            wave_cutoff: wave_cutoff.max(2.0 * PI / shortest) * (1.0 + 1e-9),
        }
    }

    /// Expected number of wave vectors: half of the sphere or disk that they fill.
    fn expected_vectors(&self) -> f64 {
        let volume: f64 = self.edges[..self.dimensions].iter().product();
        if self.dimensions == 3 {
            volume * self.wave_cutoff.powi(3) / (12.0 * PI * PI)
        } else {
            volume * self.wave_cutoff.powi(2) / (8.0 * PI)
        }
    }
}

impl EwaldPlan {
    /// Refuses settings whose table would be too long.
    pub(crate) fn check(config: &SimulationConfig, e: &Electrostatics) -> Result<()> {
        let expected = Choice::new(config, e).expected_vectors();
        let limit = 0.9 * MAX_WAVE_VECTORS as f64; // The real number differs a little.
        ensure!(
            expected < limit,
            "the Ewald sum would need about {expected:.0} wave vectors, more than the limit of {limit:.0}. Increase electrostatics.cutoff or tolerance, or use dampedShiftedForce for a system of this size"
        );
        let phases = expected * f64::from(config.simulation.count);
        ensure!(
            phases < MAX_PHASES,
            "{} particles and about {expected:.0} wave vectors are too many for a direct Ewald sum. Increase electrostatics.cutoff or tolerance, or use dampedShiftedForce for a system of this size",
            config.simulation.count
        );
        Ok(())
    }

    pub(super) fn alpha_for(config: &SimulationConfig, e: &Electrostatics) -> f64 {
        Choice::new(config, e).alpha
    }

    /// Makes the pair terms of `table` continue this sum. A table that was packed for another box
    /// than the plan can hold a slightly different `α`, and both parts must share one.
    pub fn adopt(&self, table: &mut [PairInteractionGpu]) {
        for entry in table {
            if entry.meta[0] & PAIR_COULOMB != 0 {
                entry.coulomb[1] = self.alpha as f32;
            }
        }
    }

    /// The plan for the box and the settings of `config`, or `None` without an Ewald sum.
    pub fn for_config(config: &SimulationConfig) -> Result<Option<Self>> {
        config.check_electrostatics()?;
        Ok(config.ewald().map(|e| Self::new(config, e)))
    }

    fn new(config: &SimulationConfig, e: &Electrostatics) -> Self {
        let choice = Choice::new(config, e);
        let (dimensions, edges) = (choice.dimensions, choice.edges);
        let inner = dimensions - 1;
        let limit = choice.wave_cutoff.powi(2);
        let square = |axis: usize, n: i32| {
            if axis < dimensions {
                (2.0 * PI * f64::from(n) / edges[axis]).powi(2)
            } else {
                0.0
            }
        };
        let reach = |axis: usize, rest: f64| {
            if axis < dimensions && rest > 0.0 {
                (rest.sqrt() * edges[axis] / (2.0 * PI)).floor() as i32
            } else {
                0
            }
        };
        // In two dimensions the second outer axis is z, which has the component zero only.
        let second = if dimensions == 3 { 1 } else { 2 };
        let mut vectors = Vec::new();
        let mut rows = Vec::new();
        for a in 0..=reach(0, limit) {
            let rest = limit - square(0, a);
            let widest = reach(second, rest);
            for b in if a == 0 { 0 } else { -widest }..=widest {
                let last = reach(inner, rest - square(second, b));
                let first = if a == 0 && b == 0 { 0 } else { -last };
                let mut n = [0; 3];
                n[0] = a;
                n[second] = b;
                rows.push(Row {
                    outer: [a, b],
                    first,
                    start: vectors.len(),
                    len: (last - first + 1) as usize,
                });
                vectors.extend((first..=last).map(|c| {
                    n[inner] = c;
                    n
                }));
            }
        }
        let shortest = edges[..dimensions].iter().copied().fold(f64::MAX, f64::min);
        Self {
            settings: e.clone(),
            dimensions,
            alpha: choice.alpha,
            inner,
            vectors,
            rows,
            ions: choice.ions,
            reach: choice.wave_cutoff * shortest / (2.0 * PI),
        }
    }

    /// Whether the plan was made for the settings of `config`. Its box is not compared, because
    /// the plan outlives volume moves.
    pub fn matches(&self, config: &SimulationConfig) -> bool {
        config.ewald() == Some(&self.settings)
            && (self.dimensions == 3) == config.simulation.three_dimensions
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn vectors(&self) -> &[[i32; 3]] {
        &self.vectors
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The axes of the outer components of a [`Row`], then that of the inner one.
    pub fn axes(&self) -> [usize; 3] {
        [0, 3 - self.inner, self.inner]
    }

    /// Expected errors in a box with other edges than those the plan was made for.
    pub fn error_in(&self, edges: [f32; 3]) -> ErrorEstimate {
        let active = edges[..self.dimensions].iter().map(|&x| f64::from(x));
        let shortest = active.clone().fold(f64::INFINITY, f64::min);
        ErrorEstimate::new(
            self.dimensions,
            self.ions / active.product::<f64>(),
            self.alpha,
            f64::from(self.settings.cutoff),
            2.0 * PI * self.reach / shortest,
        )
    }

    /// Whether the box has become so large that the chosen vectors miss the tolerance by far.
    pub fn outgrown(&self, edges: [f32; 3]) -> bool {
        self.settings.kmax.is_none()
            && self.error_in(edges).reciprocal > 4.0 * f64::from(self.settings.tolerance)
    }

    /// Weights of the wave vectors in the box `edges`.
    pub fn table(&self, edges: [f32; 3]) -> WaveTable {
        let d = self.dimensions;
        let edges = edges.map(f64::from);
        let volume: f64 = edges[..d].iter().product();
        let unit: [f64; 3] = std::array::from_fn(|k| if k < d { 2.0 * PI / edges[k] } else { 0.0 });
        let scale = f64::from(self.settings.constant) / volume;
        let a = self.alpha;
        let weigh = |n: &[i32; 3]| {
            let k2: f64 = (0..3).map(|i| (unit[i] * f64::from(n[i])).powi(2)).sum();
            if k2 == 0.0 {
                // The background. Its energy scales as 1/V and gives an isotropic pressure.
                let background = if d == 3 {
                    PI / (a * a)
                } else {
                    2.0 * PI.sqrt() / a
                };
                let energy = -0.5 * background * scale;
                return (energy, d as f64 * energy);
            }
            let gauss = (-k2 / (4.0 * a * a)).exp();
            // `slope` is 2k²·dG/d(k²), the part of the virial from the change of k with the box.
            let (g, slope) = if d == 3 {
                let g = 4.0 * PI / k2 * gauss;
                (g, -g * (2.0 + k2 / (2.0 * a * a)))
            } else {
                let k = k2.sqrt();
                let g = 2.0 * PI * erfc(0.5 * k / a) / k;
                (g, -g - 2.0 * PI.sqrt() / a * gauss)
            };
            (scale * g, scale * (d as f64 * g + slope))
        };
        let (energy, virial) = self.vectors.iter().map(weigh).unzip();
        let (own_energy, own_virial) = self.own_cloud(volume);
        WaveTable {
            unit,
            energy,
            virial,
            own_energy,
            own_virial,
        }
    }

    /// Energy `−k_e·s` and virial of a unit charge with the part of its own cloud that the wave
    /// vectors contain.
    fn own_cloud(&self, volume: f64) -> (f64, f64) {
        // Every vector stands for the volume (2π)^d/V. The radius of the sphere or disk that all
        // of them fill, both signs and zero included, defines the cutoff.
        let filled = (2 * self.vectors.len() - 1) as f64 / volume;
        let wave_cutoff = if self.dimensions == 3 {
            (6.0 * PI * PI * filled).cbrt()
        } else {
            (4.0 * PI * filled).sqrt()
        };
        let x = 0.5 * wave_cutoff / self.alpha;
        let gauss = (-x * x).exp() / PI.sqrt();
        let (cloud, slope) = if self.dimensions == 3 {
            ((1.0 - erfc(x)) / PI.sqrt(), 2.0 * gauss / PI.sqrt())
        } else {
            (1.0 / PI.sqrt() - gauss + x * erfc(x), erfc(x))
        };
        // The cutoff scales as the inverse of all lengths, which gives the virial.
        let scale = -f64::from(self.settings.constant) * self.alpha;
        (scale * cloud, scale * x * slope)
    }
}

/// Weights for one box. With `u = A·cos(k·r_i) + B·sin(k·r_i)`, `t = A·sin(k·r_i) − B·cos(k·r_i)`
/// and `ρ = A + iB`, a charge has the energy `q_i·Σ energy·u + q_i²·own_energy`, the virial
/// `q_i·Σ virial·u + q_i²·own_virial` and the force `q_i·Σ 2·energy·k·t`.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveTable {
    /// `2π/L` along every axis, zero along z in two dimensions.
    pub unit: [f64; 3],
    pub energy: Vec<f64>,
    pub virial: Vec<f64>,
    pub own_energy: f64,
    pub own_virial: f64,
}

impl WaveTable {
    pub fn wave_vector(&self, n: [i32; 3]) -> [f64; 3] {
        std::array::from_fn(|axis| self.unit[axis] * f64::from(n[axis]))
    }

    /// Contribution of vector `index` to `Σ r⊗f` as `[xx, yy, zz, xy, xz, yz]`, for `|ρ|² = 1`.
    pub fn stress(&self, plan: &EwaldPlan, index: usize) -> [f64; 6] {
        let k = self.wave_vector(plan.vectors[index]);
        let k2: f64 = k.iter().map(|x| x * x).sum();
        let (energy, d) = (self.energy[index], plan.dimensions);
        let along = if k2 > 0.0 {
            (self.virial[index] - d as f64 * energy) / k2
        } else {
            0.0
        };
        let diagonal = |a: usize| {
            if a < d {
                energy + along * k[a] * k[a]
            } else {
                0.0
            }
        };
        [
            diagonal(0),
            diagonal(1),
            diagonal(2),
            along * k[0] * k[1],
            along * k[0] * k[2],
            along * k[1] * k[2],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pair_of_opposite_vectors_is_stored_once() {
        for (three, edges) in [(true, [9.0, 7.0, 11.0]), (false, [13.0, 8.0, 1.0])] {
            let mut config = SimulationConfig::default();
            config.simulation.three_dimensions = three;
            config.simulation.size = edges.into();
            config.simulation.boundary = crate::BoundaryMode::Periodic;
            config.particles = vec![crate::SpeciesSpec {
                name: "A".into(),
                def: Default::default(),
            }];
            config.particles[0].def.charge = 1.0;
            let e: Electrostatics =
                serde_yaml_ng::from_str("{ method: ewald, cutoff: 3.0 }").expect("settings");
            config.electrostatics = Some(e);
            let plan = EwaldPlan::for_config(&config)
                .expect("valid settings")
                .expect("an Ewald sum");
            let mut seen = std::collections::HashSet::new();
            for n in plan.vectors() {
                assert!(seen.insert(*n), "{n:?} twice");
                assert!(n.iter().all(|&x| x == 0) || !seen.contains(&n.map(|x| -x)));
                assert!(three || n[2] == 0);
            }
            assert_eq!(plan.vectors()[0], [0; 3]);
            let [a, b, c] = plan.axes();
            for row in plan.rows() {
                for (i, n) in plan.vectors()[row.start..][..row.len].iter().enumerate() {
                    assert_eq!([n[a], n[b]], row.outer);
                    assert_eq!(n[c], row.first + i as i32);
                }
            }
            let expected = Choice::new(&config, config.ewald().expect("block")).expected_vectors();
            let count = plan.vectors().len() as f64;
            assert!((count / expected - 1.0).abs() < 0.1, "{count} {expected}");
            let error = plan.error_in(edges).total();
            assert!((0.9e-4..=1.01e-4).contains(&error), "{error:e}");
        }
    }
}
