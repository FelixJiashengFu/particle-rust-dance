//! Species-aware first-shell measurements with optional ID-aligned deformation analysis.
use crate::{deformation, spatial::SpatialGrid};
use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_core::{BoundaryMode, ParticleSnapshot};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const MAX_LAB_PARTICLES: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub center: Option<usize>,
    pub neighbor: Option<usize>,
    pub cutoff: f32,
    /// None for shells without a known target. This is a geometric criterion.
    pub target: Option<u32>,
    pub angle_deg: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalMap {
    pub step: u64,
    pub reference_step: Option<u64>,
    pub lengths: [f32; 3],
    pub is_3d: bool,
    pub periodic: bool,
    pub species: Vec<String>,
    pub probe: Probe,
    pub sites: Vec<Site>,
    pub stats: ShellStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Site {
    pub id: u32,
    pub kind: u32,
    pub position: [f32; 3],
    /// Indices into LocalMap.sites. None marks a particle outside the center selection.
    pub neighbors: Option<Vec<usize>>,
    pub mean_distance: Option<f64>,
    pub shift: Option<f64>,
    pub d2_min: Option<f64>,
    pub dilation: Option<f64>,
    pub lost: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellStats {
    pub centers: usize,
    pub mean_coordination: f64,
    pub mismatches: Option<usize>,
    pub mean_distance: Option<f64>,
    pub distance_sd: Option<f64>,
    pub angle_rms_deg: Option<f64>,
    pub rms_shift: Option<f64>,
    pub fitted: usize,
    pub mean_d2_min: Option<f64>,
    pub histogram: Vec<usize>,
}

fn validate(s: &ParticleSnapshot, probe: Probe) -> Result<()> {
    let n = s.len();
    ensure!(
        (1..=MAX_LAB_PARTICLES).contains(&n),
        "Local analysis requires 1–{MAX_LAB_PARTICLES} particles"
    );
    ensure!(
        s.types.len() == n
            && s.orig_ids.len() == n
            && s.types
                .iter()
                .all(|&t| (t as usize) < s.species_names.len()),
        "Missing species or particle IDs"
    );
    ensure!(
        s.positions.iter().flatten().all(|x| x.is_finite()),
        "Non-finite position"
    );
    let dims = if s.is_3d { 3 } else { 2 };
    ensure!(
        probe.cutoff.is_finite() && probe.cutoff > 0.,
        "Choose a positive cutoff"
    );
    for &l in &s.box_size[..dims] {
        ensure!(l.is_finite() && l > 0., "Invalid box length");
        ensure!(
            s.boundary != BoundaryMode::Periodic || 2. * probe.cutoff < l,
            "Keep the cutoff below half the shortest periodic box length"
        );
    }
    for species in [probe.center, probe.neighbor].into_iter().flatten() {
        ensure!(species < s.species_names.len(), "Unknown probe species");
    }
    ensure!(
        probe.angle_deg.is_none_or(|x| (0.0..=180.0).contains(&x)),
        "Invalid reference angle"
    );
    Ok(())
}

fn delta(s: &ParticleSnapshot, i: usize, j: usize) -> DVec3 {
    DVec3::from_array(
        s.min_image_delta(s.positions[j], s.positions[i])
            .map(f64::from),
    )
}

#[derive(Default)]
struct SiteScratch {
    cur_neighbors: Vec<usize>,
    ref_neighbors: Vec<usize>,
    sorted_neighbors: Vec<usize>,
    unit: Vec<DVec3>,
    pairs: Vec<(DVec3, DVec3)>,
}

fn neighbors_into(
    s: &ParticleSnapshot,
    grid: &SpatialGrid,
    probe: Probe,
    i: usize,
    out: &mut Vec<usize>,
) -> Result<()> {
    out.clear();
    let cutoff_sq = f64::from(probe.cutoff).powi(2);
    grid.for_each_candidate(s.positions[i], |j| {
        if i != j
            && probe.neighbor.is_none_or(|v| v == s.types[j] as usize)
            && delta(s, i, j).length_squared() < cutoff_sq
        {
            out.push(j);
        }
    });
    ensure!(
        out.len() <= 96,
        "More than 96 neighbors per site. Reduce the cutoff"
    );
    Ok(())
}

/// Reference-to-current index maps are sparse-ID safe and invariant to GPU sorting.
struct Alignment<'a> {
    start: &'a ParticleSnapshot,
    initial: Vec<usize>,
    current: Vec<usize>,
    grid: SpatialGrid,
    displacements: Option<Vec<DVec3>>,
}

impl<'a> Alignment<'a> {
    fn new(
        start: &'a ParticleSnapshot,
        now: &ParticleSnapshot,
        probe: Probe,
        ids: &HashMap<u32, usize>,
    ) -> Result<Self> {
        validate(start, probe)?;
        ensure!(
            start.len() == now.len()
                && start.is_3d == now.is_3d
                && start.boundary == now.boundary
                && start.species_names == now.species_names,
            "Incompatible reference frame"
        );
        let mut initial = vec![usize::MAX; now.len()];
        let mut current = Vec::with_capacity(now.len());
        for (j, id) in start.orig_ids.iter().enumerate() {
            let i = *ids.get(id).context("Particle ID changed between frames")?;
            ensure!(
                initial[i] == usize::MAX && start.types[j] == now.types[i],
                "Duplicate reference ID or changed species"
            );
            initial[i] = j;
            current.push(i);
        }
        let displacements = if start.unwrapped_positions.len() == start.len()
            && now.unwrapped_positions.len() == now.len()
        {
            let mut shifts: Vec<_> = initial
                .iter()
                .enumerate()
                .map(|(i, &j)| {
                    let v = |r: [f32; 3]| DVec3::from_array(r.map(f64::from));
                    let mut dr = v(now.unwrapped_positions[i]) - v(start.unwrapped_positions[j]);
                    if !now.is_3d {
                        dr.z = 0.;
                    }
                    dr
                })
                .collect();
            let drift = shifts.iter().copied().sum::<DVec3>() / now.len() as f64;
            ensure!(drift.is_finite(), "Non-finite displacement");
            for x in &mut shifts {
                *x -= drift;
            }
            Some(shifts)
        } else {
            None
        };
        let grid = SpatialGrid::build(start, None, probe.cutoff);
        Ok(Self {
            start,
            initial,
            current,
            grid,
            displacements,
        })
    }

    fn compare(
        &self,
        now: &ParticleSnapshot,
        probe: Probe,
        i: usize,
        site: &mut Site,
        scratch: &mut SiteScratch,
    ) -> Result<()> {
        let j = self.initial[i];
        neighbors_into(self.start, &self.grid, probe, j, &mut scratch.ref_neighbors)?;
        scratch.sorted_neighbors.clear();
        scratch
            .sorted_neighbors
            .extend_from_slice(&scratch.cur_neighbors);
        scratch.sorted_neighbors.sort_unstable();
        scratch.pairs.clear();
        let mut lost = 0;
        for &q in &scratch.ref_neighbors {
            let p = self.current[q];
            lost += usize::from(scratch.sorted_neighbors.binary_search(&p).is_err());
            scratch
                .pairs
                .push((delta(self.start, j, q), delta(now, i, p)));
        }
        site.lost = Some(lost);
        if let Some((d2, dilation)) = deformation::fit(&scratch.pairs, now.is_3d) {
            site.d2_min = Some(d2);
            site.dilation = Some(dilation);
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, value: f64) {
        self.n += 1;
        let d = value - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (value - self.mean);
    }

    fn combine(&mut self, other: Self) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = other;
            return;
        }
        let total = self.n + other.n;
        let delta = other.mean - self.mean;
        let n_a = self.n as f64;
        let n_b = other.n as f64;
        let n_total = total as f64;
        self.mean += delta * (n_b / n_total);
        self.m2 += other.m2 + delta * delta * (n_a * n_b / n_total);
        self.n = total;
    }

    fn average(&self) -> Option<f64> {
        (self.n > 0).then_some(self.mean)
    }
}

struct SiteEval {
    site: Site,
    distances: Moments,
    angle_errors: Moments,
}

fn evaluate_site(
    now: &ParticleSnapshot,
    grid: &SpatialGrid,
    alignment: Option<&Alignment<'_>>,
    probe: Probe,
    i: usize,
    scratch: &mut SiteScratch,
) -> Result<SiteEval> {
    let kind = now.types[i];
    let shift = alignment
        .and_then(|a| a.displacements.as_ref())
        .map(|d| d[i].length());
    let mut site = Site {
        id: now.orig_ids[i],
        kind,
        position: now.positions[i],
        neighbors: None,
        mean_distance: None,
        shift,
        d2_min: None,
        dilation: None,
        lost: None,
    };
    let mut distances = Moments::default();
    let mut angle_errors = Moments::default();
    if probe.center.is_none_or(|v| v == kind as usize) {
        neighbors_into(now, grid, probe, i, &mut scratch.cur_neighbors)?;
        scratch.unit.clear();
        for &j in &scratch.cur_neighbors {
            let r = delta(now, i, j);
            distances.add(r.length());
            if let (Some(deg), Some(direction)) = (probe.angle_deg, r.try_normalize()) {
                for &other in &scratch.unit {
                    let theta = other.dot(direction).clamp(-1., 1.).acos().to_degrees();
                    angle_errors.add((theta - deg).powi(2));
                }
                scratch.unit.push(direction);
            }
        }
        site.mean_distance = distances.average();
        if let Some(a) = alignment {
            a.compare(now, probe, i, &mut site, scratch)?;
        }
        site.neighbors = Some(scratch.cur_neighbors.clone());
    }
    Ok(SiteEval {
        site,
        distances,
        angle_errors,
    })
}

/// Neighbors use a strict radius. Distances and angles are directed from each selected center.
/// A missing fit stays absent, distinct from a measured zero residual.
pub fn local_map(
    now: &ParticleSnapshot,
    reference: Option<&ParticleSnapshot>,
    probe: Probe,
) -> Result<LocalMap> {
    validate(now, probe)?;
    let ids: HashMap<_, _> = now
        .orig_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    ensure!(ids.len() == now.len(), "Duplicate particle IDs");
    let alignment = reference
        .map(|old| Alignment::new(old, now, probe, &ids))
        .transpose()?;
    let grid = SpatialGrid::build(now, None, probe.cutoff);
    let evals: Vec<SiteEval> = (0..now.len())
        .into_par_iter()
        .map_init(SiteScratch::default, |scratch, i| {
            evaluate_site(now, &grid, alignment.as_ref(), probe, i, scratch)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut sites = Vec::with_capacity(now.len());
    let (mut distances, mut angle_errors, mut shifts, mut residuals) = (
        Moments::default(),
        Moments::default(),
        Moments::default(),
        Moments::default(),
    );
    let (mut centers, mut contacts, mut mismatches) = (0usize, 0usize, 0usize);
    let mut histogram = vec![0usize];
    for eval in evals {
        if let Some(list) = eval.site.neighbors.as_deref() {
            let count = list.len();
            centers += 1;
            contacts += count;
            if histogram.len() <= count {
                histogram.resize(count + 1, 0);
            }
            histogram[count] += 1;
            mismatches += usize::from(probe.target.is_some_and(|x| x as usize != count));
            if let Some(d) = eval.site.shift {
                shifts.add(d * d);
            }
            distances.combine(eval.distances);
            angle_errors.combine(eval.angle_errors);
            if let Some(d2) = eval.site.d2_min {
                residuals.add(d2);
            }
        }
        sites.push(eval.site);
    }
    ensure!(centers > 0, "No matching centers");
    let stats = ShellStats {
        centers,
        mean_coordination: contacts as f64 / centers as f64,
        mismatches: probe.target.map(|_| mismatches),
        mean_distance: distances.average(),
        distance_sd: (distances.n > 0).then(|| (distances.m2 / distances.n as f64).max(0.).sqrt()),
        angle_rms_deg: angle_errors.average().map(f64::sqrt),
        rms_shift: shifts.average().map(f64::sqrt),
        fitted: residuals.n,
        mean_d2_min: residuals.average(),
        histogram,
    };
    Ok(LocalMap {
        step: now.step,
        reference_step: reference.map(|r| r.step),
        lengths: now.box_size,
        is_3d: now.is_3d,
        periodic: now.boundary == BoundaryMode::Periodic,
        species: now.species_names.to_vec(),
        probe,
        sites,
        stats,
    })
}
