//! Allocate the native kernels from an existing committed state. No random
//! initialization or configuration reload occurs on a switch.
use super::driver::CuDevicePtr;
use super::{supported, Buffers, Cache, Kernel, Plan, Simulation, CHUNK, HEADER};
use anyhow::{ensure, Result};
use hive_core::barostat::Barostat;
use hive_core::electrostatics::EwaldPlan;
use hive_core::gpu_flags::{PAIR_LENNARD_JONES, PAIR_SUTTON_CHEN};
use hive_core::{
    AuxParticleGpu, BoxSize, EngineState, PairInteractionGpu, ParticleGpu, SimUniformsGpu,
    SimulationConfig, SpeciesGpu, SwTripletGpu, MAX_GRID_CELLS,
};
use hive_gpu::GpuSimulation;

/// 64-byte Ewald reciprocal wave vector record matching `layout.cuh::Wave`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Wave {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) energy: f64,
    pub(super) virial: f64,
    pub(super) self_e: f64,
    pub(super) self_v: f64,
    pub(super) pad: f64,
}

/// 128-byte device pointer table matching `layout.cuh::System`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SystemBindings {
    pub(super) p: CuDevicePtr<ParticleGpu>,
    pub(super) aux: CuDevicePtr<AuxParticleGpu>,
    pub(super) pairs: CuDevicePtr<PairInteractionGpu>,
    pub(super) species: CuDevicePtr<SpeciesGpu>,
    pub(super) triplets: CuDevicePtr<SwTripletGpu>,
    pub(super) heads: CuDevicePtr<i32>,
    pub(super) next: CuDevicePtr<i32>,
    pub(super) order: CuDevicePtr<u32>,
    pub(super) ranges: CuDevicePtr<[u32; 2]>,
    pub(super) total: CuDevicePtr<[u32; 4]>,
    pub(super) virial: CuDevicePtr<f32>,
    pub(super) stats: CuDevicePtr<[f32; 4]>,
    pub(super) steps: CuDevicePtr<SimUniformsGpu>,
    pub(super) extra: CuDevicePtr<[f32; 4]>,
    pub(super) waves: CuDevicePtr<Wave>,
    pub(super) density: CuDevicePtr<[f64; 2]>,
}

type Tables = (Vec<SpeciesGpu>, Vec<PairInteractionGpu>, Vec<SwTripletGpu>);

pub(super) fn build_tables(
    cfg: &SimulationConfig,
    ewald: Option<&EwaldPlan>,
    frame: &EngineState,
) -> Result<Tables> {
    let mut pairs = cfg.try_to_gpu_pair_table()?;
    let mut species = cfg.to_gpu_species();
    if let Some(ewald) = ewald {
        ewald.adopt(&mut pairs);
    }
    if cfg.electrostatics.is_some() {
        for (p, e) in species.iter_mut().zip(cfg.electrostatic_self_energies()) {
            p.convert_params[1] = e as f32;
        }
    }
    let triplets = cfg.try_to_gpu_sw_triplets()?;
    validate_tables(cfg, &species, &pairs, &triplets, frame)?;
    Ok((species, pairs, triplets))
}

pub(super) fn validate_tables(
    cfg: &SimulationConfig,
    species: &[SpeciesGpu],
    pairs: &[PairInteractionGpu],
    triplets: &[SwTripletGpu],
    frame: &EngineState,
) -> Result<()> {
    ensure!(
        !species.is_empty() && pairs.len() == species.len() * species.len(),
        "Invalid CUDA interaction table"
    );
    if cfg.has_stillinger_weber() {
        ensure!(
            triplets.len() == hive_core::sw_triplet_count(species.len()),
            "Invalid angular table"
        );
    }
    for p in &frame.particles {
        ensure!(
            (p.type_id() as usize) < species.len()
                && p.vel_inv_mass[3] > 0.
                && p.pos_radius
                    .into_iter()
                    .chain(p.vel_inv_mass)
                    .all(f32::is_finite),
            "Invalid CUDA input particle"
        );
    }
    Ok(())
}

impl Plan {
    pub(super) fn select_team(
        simple: bool,
        count: u32,
        override_team: Option<&str>,
    ) -> (Kernel, u32) {
        if !simple {
            return (Kernel::General, 1);
        }
        match override_team {
            Some("1") => (Kernel::Lj1, 1),
            Some("4") => (Kernel::Lj4, 4),
            Some("8") => (Kernel::Lj8, 8),
            Some("16") => (Kernel::Lj16, 16),
            _ if count <= 1024 => (Kernel::Lj16, 16),
            _ if count > 4096 => (Kernel::Lj4, 4),
            _ => (Kernel::Lj8, 8),
        }
    }

    pub(super) fn new(
        cfg: &SimulationConfig,
        u: &SimUniformsGpu,
        species: &[SpeciesGpu],
        pairs: &[PairInteractionGpu],
    ) -> Self {
        let team_env = std::env::var("PARTICLE_DANCE_CUDA_TEAM").ok();
        Self::with_team_override(cfg, u, species, pairs, team_env.as_deref())
    }

    pub(super) fn with_team_override(
        cfg: &SimulationConfig,
        u: &SimUniformsGpu,
        species: &[SpeciesGpu],
        pairs: &[PairInteractionGpu],
        override_team: Option<&str>,
    ) -> Self {
        // The fluid specialization has no species fields, switched terms or
        // wall forces. It keeps the same complete cell neighborhood and LJ law.
        let simple = species.len() == 1
            && species[0].convert_meta[1] == 0
            && pairs[0].meta[0] == PAIR_LENNARD_JONES
            && pairs[0].meta[3] == 0
            && pairs[0].harm_gauss[2] > 0.
            && u.counts[3] == 0
            && cfg.electrostatics.is_none();
        let (force, team) = Self::select_team(simple, u.counts[0], override_team);
        Self {
            force,
            team,
            metal: pairs.iter().any(|p| p.meta[0] & PAIR_SUTTON_CHEN != 0),
            has_reactions: !cfg.reactions.is_empty()
                || cfg.particles.iter().any(|p| p.def.convert_to.is_some()),
            barostat: Barostat::from_config(cfg),
        }
    }
}

impl Simulation {
    pub(in crate::studio::engines) fn new(gpu: &GpuSimulation, cache: &mut Cache) -> Result<Self> {
        let cfg = gpu.config();
        ensure!(
            supported(cfg, gpu.particle_count()),
            "Unsupported CUDA model"
        );
        let mut frame = gpu.engine_state()?;
        let n = frame.particles.len();
        ensure!(
            n == gpu.particle_count() as usize,
            "CUDA input count changed"
        );
        frame.ensure_layout(n, cfg.simulation.compensated_drift)?;
        let (species, pairs, triplets) = build_tables(cfg, gpu.ewald_plan(), &frame)?;
        let mut device = cache.take()?;
        let u = gpu.build_step_uniforms(frame.step);
        let plan = Plan::new(cfg, &u, &species, &pairs);
        if plan.has_reactions || plan.barostat.is_some() {
            device.name.push_str(" + host events");
        }
        let cells = if plan.barostat.is_some() {
            MAX_GRID_CELLS
        } else {
            u.grid_cells[3]
        };
        let mut staging = vec![[0u32; 4]; HEADER + 4 * n + frame.aux.len()];
        let mem = {
            let mut ctx = device.enter()?;
            let totals = ctx.alloc::<[u32; 4]>(staging.len())?;
            let stats = totals.offset_cast::<[f32; 4]>(1)?;
            let particles = totals.offset_cast::<ParticleGpu>(HEADER)?;
            let aux = particles.offset_cast::<AuxParticleGpu>(n)?;
            let uniforms = ctx.alloc::<SimUniformsGpu>(CHUNK)?;
            let c = cells as usize;
            let table = waves(gpu, frame.box_size);
            let wave_count = u32::try_from(table.len())?;
            let waves = if wave_count > 0 {
                ctx.upload(&table)?
            } else {
                CuDevicePtr::null()
            };
            let bindings = SystemBindings {
                p: particles,
                aux,
                pairs: ctx.upload(&pairs)?,
                species: ctx.upload(&species)?,
                triplets: ctx.upload(&triplets)?,
                heads: ctx.alloc::<i32>(c)?,
                next: ctx.alloc::<i32>(n)?,
                order: ctx.alloc::<u32>(n)?,
                ranges: ctx.alloc::<[u32; 2]>(c)?,
                total: totals,
                virial: ctx.alloc::<f32>(n)?,
                stats,
                steps: uniforms,
                extra: ctx.alloc::<[f32; 4]>(if cfg.has_stillinger_weber() || wave_count > 0 {
                    n
                } else {
                    1
                })?,
                waves,
                density: ctx.alloc::<[f64; 2]>(table.len())?,
            };
            let system = ctx.upload(&[bindings])?;
            let mem = Buffers {
                system,
                frame: totals,
                uniforms,
                cells,
                waves,
                wave_count,
            };
            mem.reset(&ctx, &frame, &mut staging)?;
            ctx.write(mem.uniforms, &[u])?;
            // Initialize the destination forces without drifting, kicking or
            // changing either clock. The source remains untouched on error.
            plan.step(&ctx, mem, &u, 0, true, true)?;
            mem.read(&ctx, &mut frame, &mut staging)?;
            mem
        };
        Ok(Self {
            device,
            frame,
            plan,
            mem,
            batch: Vec::with_capacity(CHUNK),
            staging,
            static_uniform: None,
        })
    }
}

pub(super) fn waves(gpu: &GpuSimulation, size: BoxSize) -> Vec<Wave> {
    waves_from_plan(
        gpu.ewald_plan(),
        gpu.config().simulation.three_dimensions,
        size,
    )
}

pub(super) fn waves_from_plan(
    plan: Option<&EwaldPlan>,
    three_dimensions: bool,
    size: BoxSize,
) -> Vec<Wave> {
    let Some(plan) = plan else {
        return Vec::new();
    };
    let weights = plan.table(size.as_array(three_dimensions));
    plan.vectors()
        .iter()
        .enumerate()
        .map(|(index, &mode)| {
            let [x, y, z] = weights.wave_vector(mode);
            Wave {
                x,
                y,
                z,
                energy: weights.energy[index],
                virial: weights.virial[index],
                self_e: weights.own_energy,
                self_v: weights.own_virial,
                pad: 0.,
            }
        })
        .collect()
}

/// FIRE uses the shared adaptive controller. The force evaluation, kick,
/// capped displacement and periodic wrapping all run on CUDA.
pub(super) fn fire_move(state: &mut EngineState, cfg: &SimulationConfig, u: &mut SimUniformsGpu) {
    use hive_core::fire::{FireSettings, Totals};
    let mut sum = Totals::default();
    for p in &state.particles {
        let mut f2 = 0.;
        for k in 0..3 {
            let f = f64::from(p.force_pot[k]);
            let v = f64::from(p.vel_inv_mass[k]);
            f2 += f * f;
            sum.power += f * v;
            sum.speed_sq += v * v;
        }
        sum.force_sq += f2;
        sum.max_force_sq = sum.max_force_sq.max(f2);
    }
    let motion = state.dynamics.fire.advance(&sum, &FireSettings::of(cfg));
    u.dynamics = [motion.keep, motion.push, motion.dt, motion.back];
    u.thermo_params[2] = motion.max_step;
}
