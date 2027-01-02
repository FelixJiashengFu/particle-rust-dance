//! The pair term of the `electrostatics` block. Kept in parity with `common/coulomb.wgsl`.

use super::scalar::Real;

/// `erfc(x)·exp(x²)` for `x ≥ 0`: Abramowitz and Stegun, Handbook of Mathematical Functions, formula
/// 7.1.26. Its own error of `erfc` is below `1.5e-7`. Rounding to single precision raises the largest
/// error on `0 ≤ x ≤ 4` to about `4e-7`.
#[inline(always)]
pub(super) fn scaled_erfc(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let p = -1.453_152_1 + t * 1.061_405_4;
    t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * p)))
}

/// `erfc(αr)/r` and its negative derivative.
#[inline(always)]
fn damped_real<R: Real>(r: R, alpha: R) -> (R, R) {
    let inv_r = R::ONE / r;
    if alpha <= R::ZERO {
        return (inv_r, inv_r * inv_r);
    }
    let x = alpha * r;
    let gauss = (-x * x).exp();
    let potential = x.erfc() * inv_r;
    let slope = R::FRAC_2_SQRT_PI * alpha * gauss;
    (potential, (potential + slope) * inv_r)
}

/// Energy that is subtracted from a pair so that it vanishes at the cutoff. An Ewald sum needs
/// none, because the reciprocal part continues the interaction.
#[inline]
pub(crate) fn coulomb_shift_real<R: Real>([strength, alpha, cutoff, edge]: [R; 4]) -> R {
    if cutoff <= R::ZERO {
        return R::ZERO;
    }
    if edge > R::ZERO {
        let (potential, _) = damped_real(cutoff, alpha);
        strength * (potential + edge * cutoff)
    } else if alpha > R::ZERO {
        R::ZERO
    } else {
        strength * (R::ONE / cutoff - R::HALF * edge * cutoff * cutoff)
    }
}

pub(super) fn coulomb_shift(lanes: [f32; 4]) -> f32 {
    coulomb_shift_real(lanes)
}

/// Generic damped/reaction-field/Ewald real-space Coulomb evaluator for `[k_e·q_i·q_j, α, cutoff, w]`.
#[inline(always)]
pub(crate) fn coulomb_real<R: Real>(
    r: R,
    [strength, alpha, cutoff, edge]: [R; 4],
    shift: R,
) -> (R, R) {
    if r >= cutoff {
        return (R::ZERO, R::ZERO);
    }
    let r = r.max(R::R_SAFE_MIN);
    let (v, f) = damped_real(r, alpha);
    let (v, f) = if edge > R::ZERO {
        (v + edge * r, f - edge)
    } else {
        (v - R::HALF * edge * r * r, f + edge * r)
    };
    (strength * v - shift, strength * f)
}

/// Energy and force for the lanes `[k_e·q_i·q_j, α, cutoff, w]`.
///
/// See `Electrostatics::pair_lanes` for the meaning of `w`. `shift` is [`coulomb_shift`].
#[inline]
pub fn coulomb(r: f32, lanes: [f32; 4], shift: f32) -> (f32, f32) {
    coulomb_real(r, lanes, shift)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Electrostatics;
    use crate::electrostatics::erfc;

    #[test]
    fn the_rational_formula_reproduces_erfc() {
        let worst = (0..=4000)
            .map(|i| i as f32 * 1e-3)
            .map(|x| f64::from(scaled_erfc(x) * (-x * x).exp()) - erfc(f64::from(x)))
            .fold(0.0, |worst: f64, error| worst.max(error.abs()));
        assert!(worst < 5e-7, "{worst:e}");
    }

    #[test]
    fn every_method_has_the_force_that_belongs_to_its_energy() {
        for (settings, alpha, edge_energy, edge_force) in [
            ("{ method: ewald, cutoff: 2.5 }", 1.1f64, 1e-4, 2e-3),
            ("{ method: reactionField, cutoff: 2.5 }", 0.0, 1e-6, 1e-6),
            (
                "{ method: reactionField, cutoff: 2.5, dielectric: 4 }",
                0.0,
                1e-6,
                0.06,
            ),
            (
                "{ method: dampedShiftedForce, cutoff: 2.5 }",
                0.8,
                1e-6,
                1e-6,
            ),
            (
                "{ method: dampedShiftedForce, cutoff: 2.5 }",
                0.0,
                1e-6,
                1e-6,
            ),
        ] {
            let e: Electrostatics = serde_yaml_ng::from_str(settings).expect("settings");
            let mut lanes = e.pair_lanes(alpha).map(|x| x as f32);
            lanes[0] = -1.7;
            let shift = coulomb_shift(lanes);
            let energy = |r: f32| f64::from(coulomb(r, lanes, shift).0);
            for i in 0..18 {
                let r = 0.7 + 0.1 * i as f32;
                let h = 2.0f32.powi(-7);
                let slope = -(energy(r + h) - energy(r - h)) / f64::from(2.0 * h);
                let force = f64::from(coulomb(r, lanes, shift).1);
                // The second differences leave h²/6 of the third derivative, about 6/r⁴.
                let tolerance = 1.2e-4 / f64::from(r).powi(4) + 1e-4;
                assert!((slope - force).abs() < tolerance, "{settings} at {r}");
            }
            let (v, f) = coulomb(2.499_999_8, lanes, shift);
            assert!(v.abs() < 1.8 * edge_energy, "{settings}: {v}");
            assert!(f.abs() < 1.8 * edge_force, "{settings}: {f}");
            assert_eq!(coulomb(2.5, lanes, shift), (0.0, 0.0));
        }
    }
}
