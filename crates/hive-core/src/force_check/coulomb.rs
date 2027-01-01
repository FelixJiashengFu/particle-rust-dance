//! Reference energies of the `electrostatics` block.
//!
//! The Ewald reference has a splitting of its own, which depends on the box alone, and complete
//! sums in double precision. An engine whose pair term and reciprocal part do not belong together
//! can therefore not agree with it.
use glam::DVec3;

use crate::config::{ElectrostaticsMethod, SimulationConfig};
use crate::electrostatics::{erfc, EwaldPlan};

/// `erfc(RANGE)` is below the precision of a double. The pair sum then ends at half a box edge.
const RANGE: f64 = 6.0;
/// `exp(-WAVES²)`, about `1e-11`, is the size of the reciprocal terms that are left out.
const WAVES: f64 = 5.0;

struct Reciprocal {
    alpha: f64,
    /// Wave vectors in units of `2π/L`, one of each pair, without zero.
    waves: Vec<DVec3>,
    factors: Vec<(f64, f64)>,
}

/// Charges of one frame and what they do beyond the pair terms of other potentials.
pub(super) struct Coulomb {
    constant: f64,
    cutoff: f64,
    /// `α` of a damped shifted force, or `None` for a reaction field.
    damping: Option<f64>,
    dielectric: f64,
    charges: Vec<f64>,
    fractions: Vec<DVec3>,
    edges: DVec3,
    axes: usize,
    reciprocal: Option<Reciprocal>,
}

fn phase(n: DVec3, s: DVec3) -> (f64, f64) {
    let (sin, cos) = (std::f64::consts::TAU * n.dot(s).fract()).sin_cos();
    (cos, sin)
}

impl Coulomb {
    pub fn new(
        config: &SimulationConfig,
        types: &[u32],
        positions: &[DVec3],
        edges: DVec3,
        axes: usize,
    ) -> Option<Self> {
        let settings = config.electrostatics.as_ref()?;
        let species = &config.particles;
        let charges: Vec<f64> = types
            .iter()
            .map(|&kind| species[kind as usize].def.charge.into())
            .collect();
        let fractions: Vec<DVec3> = positions.iter().map(|&x| x / edges).collect();
        let cutoff = f64::from(settings.cutoff);
        let mut coulomb = Self {
            constant: settings.constant.into(),
            cutoff,
            damping: (settings.method == ElectrostaticsMethod::DampedShiftedForce)
                .then(|| settings.shifted_force_damping()),
            dielectric: settings.dielectric.map_or(f64::INFINITY, f64::from),
            charges,
            fractions,
            edges,
            axes,
            reciprocal: None,
        };
        if settings.method == ElectrostaticsMethod::Ewald {
            coulomb.reciprocal = Some(coulomb.structure());
        }
        Some(coulomb)
    }

    fn structure(&self) -> Reciprocal {
        let active = &self.edges.to_array()[..self.axes];
        let shortest = active.iter().copied().fold(f64::INFINITY, f64::min);
        let alpha = 2.0 * RANGE / shortest;
        let limit = (2.0 * alpha * WAVES).powi(2);
        let bound = |axis: usize| -> i32 {
            if axis < self.axes {
                (limit.sqrt() * self.edges[axis] / std::f64::consts::TAU) as i32
            } else {
                0
            }
        };
        let mut waves = Vec::new();
        for x in 0..=bound(0) {
            for y in -bound(1)..=bound(1) {
                for z in -bound(2)..=bound(2) {
                    let n = DVec3::new(x.into(), y.into(), z.into());
                    let k = n * std::f64::consts::TAU / self.edges;
                    if (x, y, z) > (0, 0, 0) && k.length_squared() <= limit {
                        waves.push(n);
                    }
                }
            }
        }
        let factors = waves
            .iter()
            .map(|&n| {
                let terms = self.charges.iter().zip(&self.fractions);
                terms.fold((0.0, 0.0), |(re, im), (&q, &s)| {
                    let (cos, sin) = phase(n, s);
                    (re + q * cos, im + q * sin)
                })
            })
            .collect();
        Reciprocal {
            alpha,
            waves,
            factors,
        }
    }

    /// What `electrostatics.tolerance` admits in the engine: the RMS error of a force, and the
    /// scale of the error of the virial. Both are zero without an Ewald sum.
    ///
    /// The first follows from the error estimate. The virial of the terms beyond the wave cutoff
    /// is larger than their energy by the factor `k²/2α²`, about 20. In equilibrated salts at the
    /// default tolerance its error was 2 to 4 times the second number.
    pub fn admitted_errors(&self, config: &SimulationConfig) -> (f64, f64) {
        let Ok(Some(plan)) = EwaldPlan::for_config(config) else {
            return (0.0, 0.0);
        };
        let volume: f64 = self.edges.to_array()[..self.axes].iter().product();
        let squares: f64 = self.charges.iter().map(|q| q * q).sum();
        let ions = self.charges.iter().filter(|&&q| q != 0.0).count().max(1) as f64;
        let inverse_spacing = (ions / volume).powf(1.0 / self.axes as f64);
        let error = plan.error_in(self.edges.as_vec3().to_array()).total();
        let energy = error * self.constant * squares * inverse_spacing;
        (energy / ions * inverse_spacing, energy)
    }

    /// Distance beyond which [`Self::pair`] is zero.
    pub fn support(&self) -> f64 {
        self.reciprocal
            .as_ref()
            .map_or(self.cutoff, |r| RANGE / r.alpha)
    }

    /// Energy of unit charges with `k_e = 1`.
    fn unit_pair(&self, r: f64) -> f64 {
        let rc = self.cutoff;
        if let Some(sum) = &self.reciprocal {
            return if sum.alpha * r < RANGE {
                erfc(sum.alpha * r) / r
            } else {
                0.0
            };
        }
        if r >= rc {
            return 0.0;
        }
        match self.damping {
            Some(a) => {
                let u = |r: f64| erfc(a * r) / r;
                let gauss = 2.0 * a / std::f64::consts::PI.sqrt() * (-(a * rc).powi(2)).exp();
                u(r) - u(rc) + (u(rc) + gauss) / rc * (r - rc)
            }
            None => {
                let k = self.reaction_factor();
                1.0 / r - 1.0 / rc + k * ((r / rc).powi(2) - 1.0) / rc
            }
        }
    }

    pub fn pair(&self, i: usize, j: usize, r: f64) -> f64 {
        let strength = self.constant * self.charges[i] * self.charges[j];
        if strength == 0.0 {
            0.0
        } else {
            strength * self.unit_pair(r)
        }
    }

    fn reaction_factor(&self) -> f64 {
        if self.dielectric.is_infinite() {
            0.5
        } else {
            (self.dielectric - 1.0) / (2.0 * self.dielectric + 1.0)
        }
    }

    /// Analytic limit of the shifted unit potential minus 1/r at the origin.
    /// Sampling a small nonzero radius both cancels digits and retains a term
    /// linear in r for damped force shifting.
    fn own(&self) -> f64 {
        let coeff = std::f64::consts::FRAC_2_SQRT_PI;
        let remainder = if let Some(sum) = &self.reciprocal {
            -coeff * sum.alpha
        } else if let Some(a) = self.damping {
            let x = a * self.cutoff;
            -coeff * a * (1.0 + (-x * x).exp()) - 2.0 * erfc(x) / self.cutoff
        } else {
            -(1.0 + self.reaction_factor()) / self.cutoff
        };
        let squares: f64 = self.charges.iter().map(|q| q * q).sum();
        0.5 * self.constant * squares * remainder
    }

    /// Reciprocal energy for the structure factors that `factor` returns, with every wave vector
    /// transformed by `wave` and the volume multiplied by `growth`.
    fn far(
        &self,
        factor: impl Fn(usize) -> (f64, f64),
        wave: impl Fn(DVec3) -> DVec3,
        growth: f64,
    ) -> f64 {
        use std::f64::consts::PI;
        let Some(sum) = &self.reciprocal else {
            return 0.0;
        };
        let a = sum.alpha;
        let mut energy = 0.0;
        for (i, &n) in sum.waves.iter().enumerate() {
            let k2 = wave(n * std::f64::consts::TAU / self.edges).length_squared();
            let kernel = if self.axes == 3 {
                4.0 * PI / k2 * (-k2 / (4.0 * a * a)).exp()
            } else {
                2.0 * PI / k2.sqrt() * erfc(0.5 * k2.sqrt() / a)
            };
            let (re, im) = factor(i);
            energy += kernel * (re * re + im * im);
        }
        let net: f64 = self.charges.iter().sum();
        let background = if self.axes == 3 {
            PI / (a * a)
        } else {
            2.0 * PI.sqrt() / a
        };
        let volume = growth * self.edges.to_array()[..self.axes].iter().product::<f64>();
        self.constant / volume * (energy - 0.5 * background * net * net)
    }

    /// Everything but the pair terms after particle `id` has moved by `offset`.
    pub fn moved(&self, id: usize, offset: DVec3) -> f64 {
        let Some(sum) = &self.reciprocal else {
            return self.own();
        };
        let (q, from) = (self.charges[id], self.fractions[id]);
        let to = from + offset / self.edges;
        let factor = |i: usize| {
            let (re, im) = sum.factors[i];
            let (cos_0, sin_0) = phase(sum.waves[i], from);
            let (cos_1, sin_1) = phase(sum.waves[i], to);
            (re + q * (cos_1 - cos_0), im + q * (sin_1 - sin_0))
        };
        self.own() + self.far(factor, |k| k, 1.0)
    }

    /// Everything but the pair terms after the strain `x_a += amount·x_b` of particles and box.
    /// The fractional coordinates, and with them the structure factors, do not change.
    pub fn strained(&self, a: usize, b: usize, amount: f64) -> f64 {
        let growth = if a == b { 1.0 + amount } else { 1.0 };
        let wave = |mut k: DVec3| {
            k[b] -= amount / growth * k[a];
            k
        };
        let factor = |i: usize| {
            let sum = self.reciprocal.as_ref();
            sum.map_or((0.0, 0.0), |sum| sum.factors[i])
        };
        self.own() + self.far(factor, wave, growth)
    }
}
