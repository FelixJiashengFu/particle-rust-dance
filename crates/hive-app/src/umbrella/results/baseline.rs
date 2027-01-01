//! Lightweight pinned baseline profile snapshot for side-by-side WHAM comparison.
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
pub(crate) struct BaselineBin {
    pub center: f64,
    pub energy: Option<f64>,
    pub probability: Option<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Baseline {
    pub label: String,
    pub unit: Option<String>,
    pub bins: Vec<BaselineBin>,
}

impl Baseline {
    pub(crate) fn from_profile(label: String, profile: &Value) -> Self {
        let bins = profile["bins"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|row| {
                let count = row["count"].as_u64().unwrap_or_default();
                let center = row["center"]
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .unwrap_or(0.0);
                if count == 0 {
                    return BaselineBin {
                        center,
                        energy: None,
                        probability: None,
                    };
                }
                BaselineBin {
                    center,
                    energy: row["free_energy_kbt"].as_f64().filter(|x| x.is_finite()),
                    probability: row["probability"].as_f64().filter(|x| x.is_finite()),
                }
            })
            .collect();
        let unit = profile["unit"].as_str().map(str::to_owned);
        Self { label, bins, unit }
    }

    pub(crate) fn value_at(&self, cv: f64, probability: bool) -> Option<f64> {
        let get = |b: &BaselineBin| if probability { b.probability } else { b.energy };
        if self.bins.is_empty() {
            return None;
        }
        let pos = self
            .bins
            .partition_point(|b| b.center.total_cmp(&cv).is_lt());
        if let Some(exact) = self.bins.get(pos) {
            if (exact.center - cv).abs() <= 1e-12 {
                return get(exact);
            }
        }
        if pos == 0 || pos >= self.bins.len() {
            return None;
        }
        let left = &self.bins[pos - 1];
        let right = &self.bins[pos];
        let span = right.center - left.center;
        if span <= 0.0 || !span.is_finite() {
            return None;
        }
        let (lv, rv) = get(left).zip(get(right))?;
        let t = (cv - left.center) / span;
        Some(lv + (rv - lv) * t)
    }
}
