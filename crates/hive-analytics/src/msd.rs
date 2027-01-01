mod origin;
use crate::recent::Recent;
use origin::Coordinates;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

const DEFAULT_MSD_CAPACITY: usize = 4096;
const MAX_MSD_SPECIES: usize = 256;

/// Single mean-squared displacement sample and Einstein self-diffusion coefficient `D`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MsdPoint {
    pub time: f64,
    pub msd: f32,
    pub diffusion_coeff: f32,
    #[serde(default)]
    pub per_species_msd: Vec<f32>,
    #[serde(default)]
    pub per_species_diffusion: Vec<f32>,
}

/// Reference frame that the displacements are measured from.
#[derive(Debug, Clone, PartialEq)]
pub struct MsdOrigin {
    pub time: f64,
    pub is_3d: bool,
    /// Unwrapped position of every particle, sorted by its persistent id.
    pub positions: Vec<(u32, [f32; 3])>,
}

/// Tracks unwrapped particle displacements keyed by persistent `orig_id` across spatial-hash sorts.
#[derive(Debug, Clone)]
pub struct MsdTracker {
    t0: Option<f64>,
    is_3d: bool,
    initialized: bool,
    initial_coords: Coordinates,
    history: Recent<MsdPoint>,
    capacity: usize,
}

impl Default for MsdTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MsdTracker {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MSD_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            t0: None,
            is_3d: false,
            initialized: false,
            initial_coords: Coordinates::Dense(Vec::new()),
            history: Recent::new(Vec::new()),
            capacity: capacity.max(1),
        }
    }

    /// A tracker that continues where the one with this `origin` and `history` stopped.
    pub fn restored(origin: Option<MsdOrigin>, history: Vec<MsdPoint>, capacity: usize) -> Self {
        let mut tracker = Self::with_capacity(capacity);
        if let Some(origin) = origin {
            tracker.t0 = Some(origin.time);
            tracker.is_3d = origin.is_3d;
            tracker.initialized = true;
            tracker.initial_coords = Coordinates::from_records(origin.positions.iter().copied());
        }
        tracker.history = Recent::new(history);
        tracker
    }

    /// The reference frame, once there is one.
    pub fn origin(&self) -> Option<MsdOrigin> {
        self.initialized.then(|| MsdOrigin {
            time: self.origin_time(),
            is_3d: self.is_3d,
            positions: self.initial_coords.ordered(),
        })
    }

    /// Stores the reference unwrapped coordinates from `snapshot` and clears recorded history.
    pub fn reset(&mut self, snapshot: &ParticleSnapshot) {
        if !snapshot.sim_time.is_finite() {
            return;
        }
        self.t0 = Some(snapshot.sim_time);
        self.is_3d = snapshot.is_3d;
        self.initialized = true;
        self.history.clear();
        let coords = snapshot_unwrapped_or_pos(snapshot);
        self.initial_coords = Coordinates::from_records(
            coords
                .iter()
                .enumerate()
                .map(|(i, &pos)| (snapshot.orig_ids.get(i).copied().unwrap_or(i as u32), pos)),
        );
    }

    /// Clears both the reference coordinates and recorded MSD history.
    pub fn clear(&mut self) {
        self.initialized = false;
        self.t0 = None;
        self.initial_coords = Coordinates::Dense(Vec::new());
        self.history.clear();
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Computes MSD relative to the stored reference frame and appends an [`MsdPoint`] to history.
    /// A non-finite or non-advancing timestamp leaves the tracker unchanged.
    pub fn sample(&mut self, snapshot: &ParticleSnapshot) -> MsdPoint {
        if !snapshot.sim_time.is_finite()
            || self.t0.is_some_and(|t0| snapshot.sim_time < t0)
            || self
                .history
                .last()
                .is_some_and(|last| snapshot.sim_time <= last.time)
        {
            return self.latest().cloned().unwrap_or_default();
        }
        let max_type = snapshot
            .types
            .iter()
            .copied()
            .max()
            .map_or(0, |t| (t as usize).saturating_add(1));
        let num_species = snapshot
            .species_names
            .len()
            .max(max_type)
            .min(MAX_MSD_SPECIES);

        if !self.initialized {
            self.reset(snapshot);
            let pt = MsdPoint {
                time: snapshot.sim_time,
                msd: 0.0,
                diffusion_coeff: 0.0,
                per_species_msd: vec![0.0; num_species],
                per_species_diffusion: vec![0.0; num_species],
            };
            self.push_point(pt.clone());
            return pt;
        }

        let coords = snapshot_unwrapped_or_pos(snapshot);
        let mut sum_dr2 = 0.0f64;
        let mut matched = 0usize;
        let mut sp_dr2_sum = vec![0.0f64; num_species];
        let mut sp_matched = vec![0usize; num_species];

        for (idx, &pos) in coords.iter().enumerate() {
            let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
            if let Some(&p0) = self.initial_coords.get(oid) {
                let dx = (pos[0] - p0[0]) as f64;
                let dy = (pos[1] - p0[1]) as f64;
                let dz = if self.is_3d && snapshot.is_3d {
                    (pos[2] - p0[2]) as f64
                } else {
                    0.0
                };
                let dr2 = dx * dx + dy * dy + dz * dz;
                if dr2.is_finite() {
                    sum_dr2 += dr2;
                    matched += 1;
                    let type_id = snapshot.types.get(idx).copied().unwrap_or(0) as usize;
                    if type_id < num_species {
                        sp_dr2_sum[type_id] += dr2;
                        sp_matched[type_id] += 1;
                    }
                }
            }
        }

        let msd = if matched > 0 {
            sum_dr2 / matched as f64
        } else {
            0.0
        };
        let dim = if snapshot.is_3d { 3.0 } else { 2.0 };
        let dt_elapsed = snapshot.sim_time - self.origin_time();
        let diffusion_coeff = if dt_elapsed > 1e-12 {
            (msd / (2.0 * dim * dt_elapsed)) as f32
        } else {
            0.0
        };

        let mut per_species_msd = Vec::with_capacity(num_species);
        let mut per_species_diffusion = Vec::with_capacity(num_species);
        for s in 0..num_species {
            let sp_msd = if sp_matched[s] > 0 {
                sp_dr2_sum[s] / sp_matched[s] as f64
            } else {
                0.0
            };
            let sp_diff = if dt_elapsed > 1e-12 && sp_matched[s] > 0 {
                (sp_msd / (2.0 * dim * dt_elapsed)) as f32
            } else {
                0.0
            };
            per_species_msd.push(sp_msd as f32);
            per_species_diffusion.push(sp_diff);
        }

        let pt = MsdPoint {
            time: snapshot.sim_time,
            msd: msd as f32,
            diffusion_coeff,
            per_species_msd,
            per_species_diffusion,
        };
        self.push_point(pt.clone());
        pt
    }

    /// Restores precomputed samples for plotting. They carry no coordinates for new measurements.
    pub fn from_saved_samples(samples: Vec<MsdPoint>, origin: Option<f64>) -> Self {
        let mut tracker = Self::new();
        let first = samples.first().map(|pt| pt.time);
        tracker.t0 = origin.filter(|t| t.is_finite() && first.is_some_and(|start| *t <= start));
        for point in samples {
            tracker.push_sample(point);
        }
        tracker
    }

    /// A live tracker starts at zero until its first reference frame.
    pub fn origin_time(&self) -> f64 {
        self.t0.unwrap_or_default()
    }

    /// Legacy curve files can lack the reference even when samples are present.
    pub fn known_origin_time(&self) -> Option<f64> {
        self.t0
    }

    pub fn history(&self) -> &[MsdPoint] {
        &self.history
    }

    pub fn latest(&self) -> Option<&MsdPoint> {
        self.history.last()
    }

    /// Returns the sample nearest to `time`, clamping to the first or last retained sample
    /// when `time` is out of range, or `None` when empty or `time` is non-finite.
    pub fn at_time(&self, time: f64) -> Option<&MsdPoint> {
        if !time.is_finite() || self.history.is_empty() {
            return None;
        }
        let idx = self.history.partition_point(|p| p.time < time);
        if idx == 0 {
            Some(&self.history[0])
        } else if idx >= self.history.len() {
            self.history.last()
        } else {
            let prev = &self.history[idx - 1];
            let next = &self.history[idx];
            if (time - prev.time) <= (next.time - time) {
                Some(prev)
            } else {
                Some(next)
            }
        }
    }

    /// Appends a precomputed [`MsdPoint`] (for example from a background analytics worker)
    /// while respecting the tracker's history capacity, origin time, and monotonic timestamps.
    pub fn push_sample(&mut self, pt: MsdPoint) {
        if !pt.time.is_finite() || self.t0.is_some_and(|t0| pt.time < t0) {
            return;
        }
        if let Some(last) = self.history.last() {
            if pt.time <= last.time {
                return;
            }
        }
        self.push_point(pt);
    }

    fn push_point(&mut self, pt: MsdPoint) {
        self.history.push_bounded(pt, self.capacity);
    }
}

#[inline]
fn snapshot_unwrapped_or_pos(snapshot: &ParticleSnapshot) -> &[[f32; 3]] {
    if snapshot.unwrapped_positions.len() == snapshot.positions.len() {
        &snapshot.unwrapped_positions
    } else {
        &snapshot.positions
    }
}

#[cfg(test)]
mod tests;
