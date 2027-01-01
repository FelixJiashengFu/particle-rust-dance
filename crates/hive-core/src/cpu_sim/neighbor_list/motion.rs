//! Two conservative bounds on how far any distinct pair could have approached.
//! A uniform displacement cancels in the coordinate spans. The two largest
//! displacements also bound relative motion when those spans are loose.
use glam::Vec3;

pub(super) struct MotionBounds {
    low: Vec3,
    high: Vec3,
    first_sq: f32,
    second_sq: f32,
}

impl Default for MotionBounds {
    fn default() -> Self {
        Self {
            low: Vec3::splat(f32::INFINITY),
            high: Vec3::splat(f32::NEG_INFINITY),
            first_sq: 0.,
            second_sq: 0.,
        }
    }
}

impl MotionBounds {
    #[inline]
    pub(super) fn record(&mut self, d: Vec3) {
        let norm_sq = d.length_squared();
        if !norm_sq.is_finite() {
            self.first_sq = f32::INFINITY;
            return;
        }
        self.low = self.low.min(d);
        self.high = self.high.max(d);
        self.second_sq = self.second_sq.max(self.first_sq.min(norm_sq));
        self.first_sq = self.first_sq.max(norm_sq);
    }

    pub(super) fn merge(self, other: Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
            first_sq: self.first_sq.max(other.first_sq),
            second_sq: self
                .second_sq
                .max(other.second_sq)
                .max(self.first_sq.min(other.first_sq)),
        }
    }

    pub(super) fn covers(&self, budget: f32) -> bool {
        if !self.first_sq.is_finite() || !budget.is_finite() || budget <= 0. {
            return false;
        }
        let budget = f64::from(budget);
        f64::from(self.first_sq).sqrt() + f64::from(self.second_sq).sqrt() <= budget
            || (self.high.as_dvec3() - self.low.as_dvec3()).length_squared() <= budget * budget
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(points: &[Vec3]) -> MotionBounds {
        let mut b = MotionBounds::default();
        for &p in points {
            b.record(p);
        }
        b
    }

    #[test]
    fn two_largest_motions_survive_any_partition_including_ties() {
        let points = [Vec3::X, -Vec3::X, Vec3::Y * 0.4, Vec3::Z * 0.2];
        for split in 0..=points.len() {
            let (a, b) = points.split_at(split);
            let combined = bounds(a).merge(bounds(b));
            assert!(!combined.covers(1.99));
            assert!(combined.covers(2.0));
        }
    }

    #[test]
    fn non_finite_motion_cannot_be_hidden_by_a_later_chunk() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let invalid = bounds(&[Vec3::new(value, 0., 0.), Vec3::X]);
            assert!(!invalid.merge(bounds(&[Vec3::X])).covers(3.));
        }
        assert!(!bounds(&[Vec3::ZERO]).covers(0.));
    }
}
