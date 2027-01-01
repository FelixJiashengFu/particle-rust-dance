//! Double-precision radial kernels. Only the configured coefficients are shared
//! with the packed single-precision tables. Recompute shifts and scales here.
use crate::electrostatics::damped_coulomb;
use crate::gpu_flags::*;
use crate::potentials::{mie_validated_norm, PairCutoff};
use crate::{PairInteractionGpu, SimulationConfig};

const MIN_R: f64 = 1.0e-4;
const MAX_RATIO: f64 = 20.0;
const WCA_END: f64 = 1.122_462_048_309_373;

pub(super) struct Pair {
    pub cutoff: f64,
    pub entry: PairInteractionGpu,
    lj_edge: (f64, f64),
    yukawa_edge: f64,
    mie: [f64; 3],
    charge: [f64; 4],
    charge_edge: f64,
}

#[inline]
fn lj(r: f64, sigma: f64, epsilon: f64) -> (f64, f64) {
    let r = r.max(MIN_R);
    let q = (sigma / r).min(MAX_RATIO).powi(6);
    (
        4.0 * epsilon * q * (q - 1.0),
        48.0 * epsilon * q * (q - 0.5) / r,
    )
}

#[inline]
pub(super) fn wca(r: f64, sigma: f64, epsilon: f64) -> (f64, f64) {
    if r >= WCA_END * sigma {
        return (0., 0.);
    }
    let r = r.max(MIN_R);
    let q = (sigma / r).min(MAX_RATIO).powi(6);
    (
        4.0 * epsilon * (q - 0.5).powi(2),
        48.0 * epsilon * q * (q - 0.5) / r,
    )
}

/// z = (rc-r)/r. The force-shifted power at the cutoff is
/// ((1+z)^(n+1) - 1 - (n+1)z)/(1+z). Factor out z² before
/// evaluating so rounding cannot overwhelm the remaining potential.
fn shifted_power<const N: u32>(z: f64) -> f64 {
    let mut coefficient = 1.0;
    let mut polynomial = 1.0;
    for k in (2..N).rev() {
        coefficient *= f64::from(k + 1) / f64::from(N - k);
        polynomial = polynomial * z + coefficient;
    }
    z * z * polynomial / (1.0 + z)
}

/// Quintic taper and its negative derivative. Evaluate from the nearer
/// endpoint so the tiny remaining weight near switchOff retains its digits.
fn taper(p: &PairInteractionGpu, r: f64) -> (f64, f64) {
    let [_, _, on, off] = p.sw_angle.map(f64::from);
    if r <= on {
        return (1.0, 0.0);
    }
    if r >= off {
        return (0.0, 0.0);
    }
    let t = (r - on).min(off - r) / (off - on);
    let c = t.powi(3) * (10.0 + t * (6.0 * t - 15.0));
    let weight = if r - on < off - r { 1.0 - c } else { c };
    (weight, 30.0 * (t * (1.0 - t)).powi(2) / (off - on))
}

fn buckingham(p: &PairInteractionGpu, r: f64) -> (f64, f64) {
    let [a, b, c, floor] = p.buckingham.map(f64::from);
    let x = r.max(floor);
    let e = a * (-b * x).clamp(-60.0, 30.0).exp();
    let dispersion = c / x.powi(6).max(1e-18);
    let slope = b * e - 6.0 * dispersion / x;
    let gap = x - r;
    if gap > 0.0 {
        (
            e - dispersion + gap * (slope.max(10.0) + 250.0 * gap),
            slope.max(10.0) + 500.0 * gap,
        )
    } else {
        (e - dispersion, slope)
    }
}

impl Pair {
    pub(super) fn table(cfg: &SimulationConfig, entries: &[PairInteractionGpu]) -> Vec<Self> {
        let lanes = cfg
            .electrostatics
            .as_ref()
            .map(|e| e.pair_lanes(cfg.damping(e)));
        let n = cfg.particles.len();
        let q = |i: usize| f64::from(cfg.particles[i].def.charge);
        entries
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut charge = lanes.unwrap_or_default();
                if p.meta[0] & PAIR_COULOMB != 0 {
                    charge[0] *= q(i / n) * q(i % n);
                }
                Self::new(*p, charge)
            })
            .collect()
    }

    fn new(p: PairInteractionGpu, charge: [f64; 4]) -> Self {
        let mut cutoff = match PairCutoff::from_entry(&p) {
            PairCutoff::Finite(r) => f64::from(r),
            PairCutoff::Unbounded => f64::INFINITY,
            PairCutoff::Empty => 0.,
        };
        let [sigma, eps, wca_sigma, _] = p.lj_wca.map(f64::from);
        if p.meta[0] & !p.meta[3] & PAIR_WCA != 0 {
            cutoff = cutoff.max(WCA_END * wca_sigma);
        }
        let rc = f64::from(p.harm_gauss[2]);
        let lj_edge = if rc > 0.0 {
            lj(rc, sigma, eps)
        } else {
            (0., 0.)
        };
        let [amp, k, end, _] = p.yukawa_harm.map(f64::from);
        let yukawa_edge = if end > 0.0 {
            amp * (-k.max(0.) * end).exp() / end
        } else {
            0.
        };
        let [_, alpha, edge, slope] = charge;
        let charge_edge = if edge <= 0.0 {
            0.0
        } else if slope > 0.0 {
            damped_coulomb(alpha, edge).0 + edge * slope
        } else if alpha > 0.0 {
            0.0
        } else {
            1.0 / edge - 0.5 * slope * edge * edge
        };
        let (n, m, _) = mie_validated_norm(p.mie_gauss[2], p.mie_gauss[3]);
        let (n, m) = (f64::from(n), f64::from(m));
        let c = n / (n - m) * ((m / (n - m)) * (n / m).ln()).clamp(-60.0, 60.0).exp();
        Self {
            entry: p,
            cutoff,
            lj_edge,
            yukawa_edge,
            mie: [n, m, c],
            charge,
            charge_edge,
        }
    }

    #[inline]
    pub(super) fn lennard_jones(&self, r: f64) -> (f64, f64) {
        let [sigma, eps, ..] = self.entry.lj_wca.map(f64::from);
        let rc = f64::from(self.entry.harm_gauss[2]);
        if rc > 0.0 && r >= rc {
            return (0., 0.);
        }
        if rc > 0.0 && rc - r < 1e-4 * rc && r >= MIN_R && sigma < MAX_RATIO * r {
            let z = (rc - r) / r;
            let q = (sigma / rc).powi(6);
            let increment = |n: f64| (n * z.ln_1p()).exp_m1();
            let v = 4.0 * eps * q * (q * shifted_power::<13>(z) - shifted_power::<7>(z));
            let f = 24.0 * eps * q * (2.0 * q * increment(13.) - increment(7.)) / rc;
            return (v, f);
        }
        let (v, f) = lj(r, sigma, eps);
        let (vc, fc) = self.lj_edge;
        (v - vc + (r - rc) * fc, f - fc)
    }

    fn coulomb(&self, r: f64) -> (f64, f64) {
        let [strength, alpha, cutoff, edge] = self.charge;
        if r >= cutoff {
            return (0., 0.);
        }
        // Keep the independent energy checker on its series/fraction
        // implementation. The hot loop uses libm's double-precision erfc.
        let x = alpha * r;
        let v = if alpha == 0.0 {
            1.0 / r
        } else {
            libm::erfc(x) / r
        };
        let f = (v + std::f64::consts::FRAC_2_SQRT_PI * alpha * (-x * x).exp()) / r;
        let (v, f) = if edge > 0.0 {
            (v + edge * r, f - edge)
        } else {
            (v - 0.5 * edge * r * r, f + edge * r)
        };
        (strength * (v - self.charge_edge), strength * f)
    }

    pub(super) fn density(&self, r: f64) -> f64 {
        let [_, a, _, m] = self.entry.tersoff_a.map(f64::from);
        taper(&self.entry, r).0 * (a / r.max(MIN_R)).min(MAX_RATIO).powf(m)
    }

    /// Pair energy and signed radial force. The metal term includes the
    /// response of both embedding energies through their density slopes.
    #[inline(always)]
    pub(super) fn evaluate(&self, r: f64, cap: f64, slopes: f64) -> (f64, f64) {
        let p = &self.entry;
        let flags = p.meta[0];
        let mask = p.meta[3];
        if flags == PAIR_LENNARD_JONES && mask == 0 {
            let (v, f) = self.lennard_jones(r);
            return (v, f.clamp(-cap, cap));
        }
        self.combined(r, cap, slopes)
    }

    fn combined(&self, r: f64, cap: f64, slopes: f64) -> (f64, f64) {
        let p = &self.entry;
        let flags = p.meta[0];
        let mask = p.meta[3];
        let (s, ds) = if mask != 0 { taper(p, r) } else { (1.0, 0.0) };
        let mut energy = 0.0;
        let mut force = 0.0;
        let mut add = |flag: u32, (v, f): (f64, f64)| {
            if mask & flag == 0 {
                energy += v;
                force += f.clamp(-cap, cap);
            } else {
                energy += s * v;
                force += (s * f + ds * v).clamp(-cap, cap);
            }
        };
        let safe = r.max(MIN_R);
        if flags & PAIR_LENNARD_JONES != 0 {
            add(PAIR_LENNARD_JONES, self.lennard_jones(r));
        }
        if flags & PAIR_MORSE != 0 {
            let [de, a, re, _] = p.morse.map(f64::from);
            let arg = (a * (re - r)).clamp(-60.0, 30.0);
            let q = arg.exp();
            let diff = if arg.abs() < 1e-4 {
                arg.exp_m1()
            } else {
                q - 1.0
            };
            add(PAIR_MORSE, (de * q * (q - 2.0), 2.0 * a * de * q * diff));
        }
        if flags & PAIR_YUKAWA != 0 {
            let [amp, k, rc, _] = p.yukawa_harm.map(f64::from);
            if rc <= 0. || r < rc {
                let k = k.max(0.);
                let v = amp * (-k * safe).exp() / safe;
                add(PAIR_YUKAWA, (v - self.yukawa_edge, v * (k + 1.0 / safe)));
            }
        }
        if flags & PAIR_COULOMB != 0 {
            add(PAIR_COULOMB, self.coulomb(safe));
        }
        if flags & PAIR_WCA != 0 {
            add(PAIR_WCA, wca(r, p.lj_wca[2].into(), p.lj_wca[3].into()));
        }
        if flags & PAIR_BUCKINGHAM != 0 {
            add(PAIR_BUCKINGHAM, buckingham(p, safe));
        }
        if flags & PAIR_HARMONIC != 0 {
            let [re, rc, ..] = p.harm_gauss.map(f64::from);
            if rc <= 0. || r < rc {
                let dr = r - re;
                let k = f64::from(p.yukawa_harm[3]);
                add(PAIR_HARMONIC, (0.5 * k * dr * dr, -k * dr));
            }
        }
        if flags & PAIR_MIE != 0 {
            let [n, m, c] = self.mie;
            let [sigma, eps, ..] = p.mie_gauss.map(f64::from);
            let log = (sigma / safe).clamp(1e-6, MAX_RATIO).ln();
            let power = |p: f64| (p * log).clamp(-60.0, 60.0).exp();
            let (a, b) = (power(n), power(m));
            add(
                PAIR_MIE,
                (c * eps * (a - b), c * eps * (n * a - m * b) / safe),
            );
        }
        if flags & PAIR_GAUSSIAN != 0 {
            let [a, width, center, _] = p.gaussian.map(f64::from);
            let d = r - center;
            let scaled = d / (width * width).max(1.0e-8);
            let v = a * (-0.5 * d * scaled).exp();
            add(PAIR_GAUSSIAN, (v, v * scaled));
        }
        if flags & PAIR_SUTTON_CHEN != 0 {
            let [eps, a, n, m] = p.tersoff_a.map(f64::from);
            let x = (a / safe).min(MAX_RATIO);
            let v = eps * x.powf(n);
            let density = x.powf(m);
            energy += s * v;
            force += (s * (n * v + slopes * m * density) / safe + ds * (v + slopes * density))
                .clamp(-cap, cap);
        }
        (energy, force)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn force_shift_keeps_the_quadratic_energy_just_inside_the_cutoff() {
        let mut p = PairInteractionGpu::default();
        p.meta[0] = PAIR_LENNARD_JONES;
        p.lj_wca = [1., 1., 0., 0.];
        p.harm_gauss[2] = 2.5;
        let pair = Pair::new(p, [0.; 4]);
        let rc = 2.5_f64;
        let q = (1.0 / rc).powi(6);
        let curvature = 24.0 * q * (26.0 * q - 7.0) / rc.powi(2);
        for r in [rc.next_down(), rc - 1e-12, rc - 1e-9] {
            let (energy, force) = pair.lennard_jones(r);
            let dr = r - rc;
            assert!((energy / (0.5 * dr * dr * curvature) - 1.0).abs() < 1e-8);
            assert!((force / (-dr * curvature) - 1.0).abs() < 1e-8);
        }
        assert_eq!(pair.lennard_jones(rc), (0., 0.));
        assert_eq!(pair.lennard_jones(rc.next_up()), (0., 0.));
    }
}
