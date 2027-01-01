//! Fixed-volume CPU solver. Coordinates, velocities, unwrapped displacements,
//! force evaluation, reductions and both velocity-Verlet kicks stay in f64.
//! The common records only carry the view used for display and engine handoff.
#![forbid(unsafe_code)]

mod advance;
mod forces;
mod radial;
mod search;
mod sums;

use anyhow::{ensure, Result};
use glam::DVec3;
use serde::Serialize;

use super::{CpuEngine, CpuSimulation, FarField};
use crate::{
    AuxParticleGpu, BarostatMode, ForceKind, GpuStatsOut, IntegratorMode, PairInteractionGpu,
    ParticleF64, ParticleGpu, PrecisionState, SimulationConfig, SpeciesGpu, ThermostatMode,
};
use radial::Pair;
use search::{Geometry, Search};

/// Totals evaluated before rounding to the portable viewport format.
#[derive(Debug, Copy, Clone, PartialEq, Serialize)]
pub struct PrecisionTotals {
    pub kinetic_energy: f64,
    pub potential_energy: f64,
    pub total_energy: f64,
    pub virial: f64,
    pub pressure: f64,
    pub sum_v2: f64,
    pub momentum: [f64; 3],
}

impl PrecisionTotals {
    pub(super) fn portable(self) -> GpuStatsOut {
        GpuStatsOut {
            sum_v2: self.sum_v2 as f32,
            sum_ke: self.kinetic_energy as f32,
            sum_pe: self.potential_energy as f32,
            sum_virial: self.virial as f32,
        }
    }
}

pub(super) struct Precision {
    pub state: PrecisionState,
    pairs: Vec<Pair>,
    geom: Geometry,
    search: Search,
    interacting: bool,
    metal: bool,
    slopes: Vec<f64>,
    scratch: Vec<forces::Resultant>,
}

impl CpuEngine {
    pub fn uses_f64(self) -> bool {
        matches!(self, Self::F64 | Self::Yoshida4)
    }

    /// Check capabilities before transferring a running Studio session or changing a model.
    pub fn validate_precision(self, cfg: &SimulationConfig) -> Result<()> {
        if !self.uses_f64() {
            return Ok(());
        }
        let s = &cfg.simulation;
        if self == Self::Yoshida4 {
            ensure!(s.boundary == crate::BoundaryMode::Periodic
                && s.integrator == IntegratorMode::VelocityVerlet
                && s.thermostat == ThermostatMode::None
                && s.remove_drift == 0 && s.barostat == BarostatMode::None,
                "cpu-yoshida4 requires periodic velocityVerlet with thermostat: none, barostat: none and removeDrift: 0");
        }
        ensure!(
            s.barostat == BarostatMode::None,
            "cpu-f64 requires a fixed volume"
        );
        ensure!(
            matches!(
                s.integrator,
                IntegratorMode::VelocityVerlet | IntegratorMode::Langevin
            ),
            "cpu-f64 supports velocityVerlet and Langevin (BAOAB) integration"
        );
        ensure!(
            s.integrator != IntegratorMode::VelocityVerlet
                || s.thermostat != ThermostatMode::NoseHoover,
            "cpu-f64 does not support the Nose-Hoover thermostat"
        );
        ensure!(
            cfg.reactions.is_empty() && cfg.particles.iter().all(|p| p.def.convert_to.is_none()),
            "cpu-f64 requires fixed species without reactions or conversions"
        );
        ensure!(cfg.three_body.is_empty() && !cfg.has_stillinger_weber() && !cfg.requires_local_count(),
            "cpu-f64 supports radial forces and Sutton-Chen metals, without angular or bond-order forces");
        ensure!(
            cfg.individual.iter().all(|p| matches!(
                p.kind,
                ForceKind::Gravity | ForceKind::ElectricField | ForceKind::HarmonicTrap
            )),
            "cpu-f64 supports gravity, electric fields and harmonic traps as external forces"
        );
        Ok(())
    }
}

impl Precision {
    pub(super) fn new(
        cfg: &SimulationConfig,
        table: &[PairInteractionGpu],
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        species: &[SpeciesGpu],
    ) -> Result<Self> {
        let geom = Geometry::new(cfg);
        let pairs = Pair::table(cfg, table);
        let search = Search::new(cfg, &pairs, geom);
        let n = particles.len();
        let errors = aux[n..].as_chunks::<2>().0;
        let mut state = PrecisionState::default();
        state.particles.try_reserve_exact(n)?;
        for (i, p) in particles.iter().enumerate() {
            let kind = p.type_id();
            let sp = species
                .get(kind as usize)
                .ok_or_else(|| anyhow::anyhow!("Unknown cpu-f64 species {kind}"))?;
            let v = |a: [f32; 4]| DVec3::new(a[0].into(), a[1].into(), a[2].into());
            let mut position = v(p.pos_radius);
            let mut unwrapped = v(aux[i].unwrapped_local);
            let mut velocity = v(p.vel_inv_mass);
            if let Some(residuals) = errors.get(i) {
                position += v(residuals[0].unwrapped_local);
                unwrapped += v(residuals[1].unwrapped_local);
            }
            if geom.axes == 2 {
                position.z = 0.0;
                unwrapped.z = 0.0;
                velocity.z = 0.0;
            }
            if geom.boundary == crate::BoundaryMode::Periodic {
                for k in 0..geom.axes {
                    position[k] = advance::wrap(position[k], geom.edges[k]);
                }
            }
            state.particles.push(ParticleF64 {
                id: p.orig_id(),
                kind,
                position,
                velocity,
                unwrapped,
                mass: mass(p, sp),
                ..Default::default()
            });
        }
        state.validate(particles)?;
        Ok(Self {
            state,
            geom,
            search,
            pairs,
            interacting: !cfg.pairwise.is_empty() || cfg.electrostatics.is_some(),
            metal: cfg.has_sutton_chen(),
            slopes: Vec::new(),
            scratch: Vec::new(),
        })
    }

    pub(super) fn reconfigure(&mut self, cfg: &SimulationConfig, table: &[PairInteractionGpu]) {
        self.pairs = Pair::table(cfg, table);
        self.geom = Geometry::new(cfg);
        if self.geom.boundary == crate::BoundaryMode::Periodic {
            for p in &mut self.state.particles {
                for k in 0..self.geom.axes {
                    p.position[k] = advance::wrap(p.position[k], self.geom.edges[k]);
                }
            }
        }
        self.search = Search::new(cfg, &self.pairs, self.geom);
    }

    pub(super) fn builds(&self) -> u64 {
        self.search.builds
    }

    /// Update the single-precision view and, when requested, the residuals
    /// expected by a compensated CPU or GPU engine after a live transfer.
    pub(super) fn project(&self, particles: &mut [ParticleGpu], aux: &mut [AuxParticleGpu]) {
        let (records, tail) = aux.split_at_mut(particles.len());
        let errors = tail.as_chunks_mut::<2>().0;
        for (i, ((p, q), a)) in self
            .state
            .particles
            .iter()
            .zip(particles)
            .zip(records)
            .enumerate()
        {
            q.pos_radius[..3].copy_from_slice(&p.position.as_vec3().to_array());
            q.vel_inv_mass[..3].copy_from_slice(&p.velocity.as_vec3().to_array());
            q.force_pot = p
                .force
                .as_vec3()
                .extend(p.potential_energy as f32)
                .to_array();
            a.unwrapped_local[..3].copy_from_slice(&p.unwrapped.as_vec3().to_array());
            if let Some(errors) = errors.get_mut(i) {
                for (slot, x) in errors.iter_mut().zip([p.position, p.unwrapped]) {
                    let residual = x - x.as_vec3().as_dvec3();
                    slot.unwrapped_local = residual.as_vec3().extend(0.0).to_array();
                }
            }
        }
    }
}

/// Preserve a frame's custom inertia. Otherwise use the original mass, not the
/// reciprocal of the already rounded reciprocal in the viewport.
pub(super) fn mass(p: &ParticleGpu, sp: &SpeciesGpu) -> f64 {
    if p.vel_inv_mass[3] == sp.phys[2] {
        f64::from(sp.phys[1])
    } else {
        1.0 / f64::from(p.vel_inv_mass[3])
    }
}

impl CpuSimulation {
    /// Both double-precision engines use the same forces and checkpoint layout.
    /// Switch the integration schedule without round-tripping through a viewport.
    pub fn switch_precision_engine(&mut self, engine: CpuEngine) -> Result<()> {
        ensure!(
            self.precise.is_some() && engine.uses_f64(),
            "Both engines must use double precision"
        );
        engine.validate_precision(&self.effective_config)?;
        self.grid.engine = engine;
        Ok(())
    }

    pub fn precision_state(&self) -> Option<&PrecisionState> {
        self.precise.as_ref().map(|p| &p.state)
    }

    pub fn precision_totals(&self) -> Option<PrecisionTotals> {
        self.precise
            .as_ref()
            .map(|p| p.totals(&self.effective_config))
    }

    pub(super) fn initialize_precise(&mut self) {
        let p = self.precise.as_mut().expect("cpu-f64 state");
        p.compute(
            &self.effective_config,
            &self.species_gpu,
            self.far_field.as_mut(),
        );
        self.last_virial = p.state.virial as f32;
        p.project(&mut self.particles, &mut self.aux);
    }
}
