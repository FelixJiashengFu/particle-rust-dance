//! Independent double-precision energies for numerical differentiation.
//! Share the configured coefficients, never the force kernels, clipping or grid.
use crate::gpu_flags::*;
use crate::gpu_types::PairInteractionGpu;

fn lj(r: f64, sigma: f64, epsilon: f64) -> f64 {
    let t = (sigma / r).powi(6);
    4.0 * epsilon * t * (t - 1.0)
}

pub(super) fn wca(r: f64, sigma: f64, epsilon: f64) -> f64 {
    if r >= 2.0_f64.powf(1.0 / 6.0) * sigma {
        return 0.0;
    }
    lj(r, sigma, epsilon) + epsilon
}

fn buckingham(r: f64, [a, b, c, floor]: [f64; 4]) -> f64 {
    let x = r.max(floor);
    let repulsive = a * (-b * x).exp();
    let attractive = c / x.powi(6);
    let slope = (b * repulsive - 6.0 * attractive / x).max(10.0);
    repulsive - attractive + slope * (x - r) + 250.0 * (x - r).powi(2)
}

fn switched(r: f64, p: &PairInteractionGpu) -> f64 {
    let [_, _, on, off] = p.sw_angle.map(f64::from);
    let x = ((r - on) / (off - on)).clamp(0.0, 1.0);
    (1.0 - x).powi(3) * (1.0 + 3.0 * x + 6.0 * x * x)
}

/// Support of the *reference* radial energy. Read the mathematical
/// parameters directly. Using the engine's range hints here would hide
/// an incorrectly shortened neighbor search. Unknown terms keep all pairs.
pub(super) fn support(p: &PairInteractionGpu) -> f64 {
    let switched = p.meta[3];
    let unswitched = p.meta[0] & !switched;
    let bounded = PAIR_WCA | PAIR_LENNARD_JONES | PAIR_HARMONIC | PAIR_YUKAWA;
    // The site's range already includes the radial SW and bond-order terms. The caller adds that
    // of the charges, whose reference has a range of its own.
    let site = PAIR_TERSOFF_SIMPLE | PAIR_COORDINATION | PAIR_STILLINGER_WEBER | PAIR_COULOMB;
    if unswitched & !(bounded | site) != 0 {
        return f64::INFINITY;
    }
    let mut upper = if switched != 0 {
        f64::from(p.sw_angle[3])
    } else {
        0.0
    };
    if unswitched & PAIR_WCA != 0 {
        upper = upper.max(2.0_f64.powf(1.0 / 6.0) * f64::from(p.lj_wca[2]));
    }
    for (kind, rc) in [
        (PAIR_LENNARD_JONES, p.harm_gauss[2]),
        (PAIR_HARMONIC, p.harm_gauss[1]),
        (PAIR_YUKAWA, p.yukawa_harm[2]),
    ] {
        if unswitched & kind != 0 {
            if rc <= 0.0 {
                return f64::INFINITY;
            }
            upper = upper.max(f64::from(rc));
        }
    }
    upper
}

/// Symmetric two-body terms only. Both directed site energies of a
/// coordination-dependent bond are counted separately by the caller.
pub(super) fn energy(p: &PairInteractionGpu, r: f64) -> f64 {
    let flags = p.meta[0];
    let mask = p.meta[3];
    let weight = if mask == 0 { 1.0 } else { switched(r, p) };
    let mut sum = 0.0;
    let mut term = |kind: u32, value: fn(&PairInteractionGpu, f64) -> f64| {
        if flags & kind != 0 {
            if mask & kind == 0 {
                sum += value(p, r);
            } else if weight > 0.0 {
                sum += weight * value(p, r);
            }
        }
    };
    term(PAIR_LENNARD_JONES, |p, r| {
        let [sigma, eps, ..] = p.lj_wca.map(f64::from);
        let rc = f64::from(p.harm_gauss[2]);
        if rc <= 0.0 {
            return lj(r, sigma, eps);
        }
        if r >= rc {
            return 0.0;
        }
        let q = (sigma / rc).powi(6);
        let edge_force = 24.0 * eps * q * (2.0 * q - 1.0) / rc;
        lj(r, sigma, eps) - lj(rc, sigma, eps) + (r - rc) * edge_force
    });
    term(PAIR_WCA, |p, r| {
        let [_, _, sigma, eps] = p.lj_wca.map(f64::from);
        wca(r, sigma, eps)
    });
    term(PAIR_MORSE, |p, r| {
        let [depth, a, re, _] = p.morse.map(f64::from);
        let q = (a * (re - r)).exp();
        depth * q * (q - 2.0)
    });
    term(PAIR_YUKAWA, |p, r| {
        let [strength, k, rc, _] = p.yukawa_harm.map(f64::from);
        let u = |x: f64| strength * (-k.max(0.0) * x).exp() / x;
        if rc <= 0.0 {
            u(r)
        } else if r >= rc {
            0.0
        } else {
            u(r) - u(rc)
        }
    });
    term(PAIR_BUCKINGHAM, |p, r| {
        buckingham(r, p.buckingham.map(f64::from))
    });
    term(PAIR_HARMONIC, |p, r| {
        let [re, rc, ..] = p.harm_gauss.map(f64::from);
        if rc > 0.0 && r >= rc {
            return 0.0;
        }
        0.5 * f64::from(p.yukawa_harm[3]) * (r - re).powi(2)
    });
    term(PAIR_MIE, |p, r| {
        let [sigma, eps, n, m] = p.mie_gauss.map(f64::from);
        let c = n / (n - m) * (n / m).powf(m / (n - m));
        c * eps * ((sigma / r).powf(n) - (sigma / r).powf(m))
    });
    term(PAIR_GAUSSIAN, |p, r| {
        let [a, width, center, _] = p.gaussian.map(f64::from);
        a * (-0.5 * (r - center).powi(2) / width.powi(2).max(1e-8)).exp()
    });
    // The repulsion of a metal. The caller adds the embedding energy, which is no sum over pairs.
    term(PAIR_SUTTON_CHEN, |p, r| {
        let [eps, a, n, _] = p.tersoff_a.map(f64::from);
        eps * (a / r).powf(n)
    });
    term(PAIR_STILLINGER_WEBER, |p, r| {
        let [eps, sigma, a, big_a] = p.sw_two.map(f64::from);
        let [big_b, power, q, _] = p.sw_three.map(f64::from);
        if r >= a * sigma {
            return 0.0;
        }
        let t = sigma / r;
        eps * big_a * (big_b * t.powf(power) - t.powf(q)) * (sigma / (r - a * sigma)).exp()
    });
    sum
}

/// What a neighbor at distance `r` adds to the density of a metal atom.
pub(super) fn metal_density(p: &PairInteractionGpu, r: f64) -> f64 {
    let [_, a, _, m] = p.tersoff_a.map(f64::from);
    switched(r, p) * (a / r).powf(m)
}

pub(super) fn cutoff(r: f64, center: f64, width: f64) -> f64 {
    let x = ((r - center) / width.max(1e-5)).clamp(-1.0, 1.0);
    0.5 * (1.0 - (std::f64::consts::FRAC_PI_2 * x).sin())
}

pub(super) fn directed_bond(p: &PairInteractionGpu, r: f64, z: f64) -> f64 {
    let [a, b, lambda_1, lambda_2] = p.tersoff_a.map(f64::from);
    let [beta, n, center, width] = p.tersoff_b.map(f64::from);
    let n = n.max(1e-3);
    // log(1+x^n) evaluated without overflowing at high coordination.
    let x = beta.max(0.0) * z;
    let y = n * x.ln();
    let order = (-0.5 * (y.max(0.0) + (-y.abs()).exp().ln_1p()) / n).exp();
    0.5 * cutoff(r, center, width) * (a * (-lambda_1 * r).exp() - b * order * (-lambda_2 * r).exp())
}
