//! Preserve the input float when text is read back. Keep familiar widths for ordinary
//! values, without turning small velocities or neighboring timestamps into zeros.
use std::fmt::{self, Display};

pub(super) struct Decimal<T>(pub(super) T);

impl<T: ryu::Float> Display for Decimal<T> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buffer = ryu::Buffer::new();
        let value = buffer.format(self.0);
        f.write_str(value)?;
        f.write_str(zero_padding(value, f.precision().unwrap_or(6)))
    }
}

#[inline]
fn zero_padding(text: &str, digits: usize) -> &'static str {
    // Never pad an exponent. Appending a zero would multiply its magnitude by ten.
    if text.as_bytes().contains(&b'e') {
        return "";
    }
    let Some((_, fraction)) = text.split_once('.') else {
        return "";
    };
    &"00000000"[..digits.saturating_sub(fraction.len()).min(8)]
}

/// The hot path in an XYZ row. Validation has already checked every field for finiteness.
#[inline]
pub(super) fn write_column(writer: &mut impl std::io::Write, value: f32) -> std::io::Result<()> {
    if value == 0.0 {
        return writer.write_all(if value.is_sign_negative() {
            b" -0.000000"
        } else {
            b" 0.000000"
        });
    }
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format_finite(value);
    writer.write_all(b" ")?;
    writer.write_all(text.as_bytes())?;
    writer.write_all(zero_padding(text, 6).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_round_trip_with_zeros_extreme_exponents_and_subnormals() {
        for value in [
            0.,
            -0.,
            1.,
            -1.5,
            f32::from_bits(1),
            1.2e-20,
            1.23e19,
            f32::MAX,
        ] {
            let s = Decimal(value).to_string();
            assert_eq!(s.parse::<f32>().unwrap().to_bits(), value.to_bits(), "{s}");
        }
        for value in [
            0.,
            -0.,
            1.,
            1. + 1e-12,
            f64::from_bits(1),
            -1.2345e180,
            f64::MAX,
        ] {
            let s = format!("{:.8}", Decimal(value));
            assert_eq!(s.parse::<f64>().unwrap().to_bits(), value.to_bits(), "{s}");
        }
        assert_eq!(format!("{:.8}", Decimal(1.25)), "1.25000000");
        assert_eq!(Decimal(0.4_f32).to_string(), "0.400000");
    }
}
