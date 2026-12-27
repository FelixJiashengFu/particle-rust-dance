//! The complementary error function in double precision, for tables and reference sums.

use std::f64::consts::PI;

/// `erfc(x)` with a relative error below about `1e-12`.
///
/// Small arguments use the series DLMF 7.6.2, whose terms are all positive. Large ones use the
/// continued fraction DLMF 7.9.3, because `1 - erf(x)` would lose all digits there
/// (<https://dlmf.nist.gov/7.6>, <https://dlmf.nist.gov/7.9>).
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    let gauss = (-x * x).exp();
    if x < 2.0 {
        let mut term = x;
        let mut sum = x;
        let mut n = 1.0;
        while term > 1e-17 * sum {
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
            n += 1.0;
        }
        return 1.0 - 2.0 / PI.sqrt() * gauss * sum;
    }
    // The fraction converges faster for larger arguments.
    let terms = 12 + (450.0 / (x * x)) as u32;
    let tail = (1..=terms)
        .rev()
        .fold(x, |below, n| x + 0.5 * f64::from(n) / below);
    gauss / (PI.sqrt() * tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_agrees_with_tabulated_values() {
        // Abramowitz and Stegun, Handbook of Mathematical Functions, tables 7.1 and 7.3.
        for (x, expected) in [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.5, 0.033_894_853_524_689_27),
            (2.0, 0.004_677_734_981_047_266),
            (3.0, 2.209_049_699_858_544e-5),
            (5.0, 1.537_459_794_428_035e-12),
        ] {
            let error = (erfc(x) - expected).abs() / expected;
            assert!(error < 1e-12, "erfc({x}) is off by {error:e}");
            assert!((erfc(-x) - (2.0 - expected)).abs() < 1e-14);
        }
        // Both branches meet where they change.
        let slope = 2.0 / PI.sqrt() * (-4.0f64).exp();
        let jump = erfc(2.0 - 1e-9) - erfc(2.0) - 1e-9 * slope;
        assert!(jump.abs() < 1e-14, "{jump:e}");
    }
}
