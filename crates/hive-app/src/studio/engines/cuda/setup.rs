//! Allocate the native kernels from an existing committed state. No random
//! initialization or configuration reload occurs on a switch.
use super::{supported, Buffers, Cache, Kernel, Plan, Simulation, CHUNK, HEADER};
use anyhow::{ensure, Result};
use hive_core::barostat::Barostat;
use hive_core::gpu_flags::{PAIR_LENNARD_JONES, PAIR_SUTTON_CHEN};
use hive_core::{
    BoxSize, EngineState, PairInteractionGpu, SimUniformsGpu, SimulationConfig, SpeciesGpu,
    SwTripletGpu, MAX_GRID_CELLS,
};
use hive_gpu::GpuSimulation;

type Tables = (Vec<SpeciesGpu>, Vec<PairInteractionGpu>, Vec<SwTripletGpu>);
fn tables(gpu: &GpuSimulation, frame: &EngineState) -> Result<Tables> {
    let cfg = gpu.config();
    let mut pairs = cfg.try_to_gpu_pair_table()?;
    let mut species = cfg.to_gpu_species();
    if let Some(ewald) = gpu.ewald_plan() {
        ewald.adopt(&mut pairs);
    }
    if cfg.electrostatics.is_some() {
        for (p, e) in species.iter_mut().zip(cfg.electrostatic_self_energies()) {
            p.set_electrostatic_self_energy(e as f32);
        }
    }
    let triplets = cfg.try_to_gpu_sw_triplets()?;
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
    Ok((species, pairs, triplets))
}

impl Plan {
    fn new(
        cfg: &SimulationConfig,
        u: &SimUniformsGpu,
        species: &[hive_core::SpeciesGpu],
        pairs: &[hive_core::PairInteractionGpu],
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
        let (force, team) = if simple {
            match std::env::var("PARTICLE_DANCE_CUDA_TEAM").as_deref() {
                Ok("1") => (Kernel::Lj1, 1),
                Ok("4") => (Kernel::Lj4, 4),
                Ok("8") => (Kernel::Lj8, 8),
                Ok("16") => (Kernel::Lj16, 16),
                _ if u.counts[0] <= 1024 => (Kernel::Lj16, 16),
                _ if u.counts[0] > 4096 => (Kernel::Lj4, 4),
                _ => (Kernel::Lj8, 8),
            }
        } else {
            (Kernel::General, 1)
        };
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
        let (species, pairs, triplets) = tables(gpu, &frame)?;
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
            let stats = totals + 16;
            let particles = totals + (16 * HEADER) as u64;
            let aux = particles + std::mem::size_of_val(frame.particles.as_slice()) as u64;
            let uniforms = ctx.alloc::<SimUniformsGpu>(CHUNK)?;
            let c = cells as usize;
            let table = waves(gpu, frame.box_size);
            let wave_count = u32::try_from(table.len())?;
            let waves = if wave_count > 0 {
                ctx.upload(&table)?
            } else {
                0
            };
            let bindings: [u64; 16] = [
                particles,
                aux,
                ctx.upload(&pairs)?,
                ctx.upload(&species)?,
                ctx.upload(&triplets)?,
                ctx.alloc::<i32>(c)?,
                ctx.alloc::<i32>(n)?,
                ctx.alloc::<u32>(n)?,
                ctx.alloc::<[u32; 2]>(c)?,
                totals,
                ctx.alloc::<f32>(n)?,
                stats,
                uniforms,
                ctx.alloc::<[f32; 4]>(if cfg.has_stillinger_weber() || wave_count > 0 {
                    n
                } else {
                    1
                })?,
                waves,
                ctx.alloc::<[f64; 2]>(table.len())?,
            ];
            let system = ctx.upload(&bindings)?;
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

pub(super) fn waves(gpu: &GpuSimulation, size: BoxSize) -> Vec<[f64; 8]> {
    let Some(plan) = gpu.ewald_plan() else {
        return Vec::new();
    };
    let weights = plan.table(size.as_array(gpu.config().simulation.three_dimensions));
    plan.vectors()
        .iter()
        .enumerate()
        .map(|(index, &mode)| {
            let [x, y, z] = weights.wave_vector(mode);
            [
                x,
                y,
                z,
                weights.energy[index],
                weights.virial[index],
                weights.own_energy,
                weights.own_virial,
                0.,
            ]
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
