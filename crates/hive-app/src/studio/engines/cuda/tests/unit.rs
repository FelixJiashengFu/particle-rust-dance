//! GPU-free unit tests for the CUDA backend's setup, planning, session cache,
//! typed device pointers, and embedded PTX verification.
use super::super::driver::{decompress_embedded_ptx, CuDevicePtr, Kernel, KERNEL_NAMES};
use super::super::setup::{build_tables, fire_move, validate_tables, waves_from_plan};
use super::super::{Cache, Plan};
use crate::studio::engines::DEMO;
use hive_core::electrostatics::EwaldPlan;
use hive_core::gpu_flags::{INDIV_GRAVITY, PAIR_LENNARD_JONES, PAIR_MORSE, PAIR_SUTTON_CHEN};
use hive_core::{parse_yaml_config, BoxSize, CpuSimulation, ParticleGpu, SimulationConfig};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn demo_config() -> SimulationConfig {
    parse_yaml_config(DEMO).unwrap()
}

#[test]
fn embedded_ptx_decompresses_with_target_and_all_14_kernels() {
    let ptx = decompress_embedded_ptx().expect("embedded studio.ptx.gz must decompress");
    assert_eq!(ptx.last(), Some(&0), "PTX payload must be NUL-terminated");
    let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).expect("PTX must be valid UTF-8");
    assert!(
        text.contains(".target sm_75"),
        "PTX must target compute capability 7.5"
    );
    assert_eq!(KERNEL_NAMES.len(), 14);
    for name in KERNEL_NAMES {
        let entry = format!(".entry {}(", name.to_str().unwrap());
        assert!(
            text.contains(&entry),
            "embedded PTX missing kernel entry `{entry}`"
        );
    }
}

#[test]
fn setup_tables_validates_species_pairs_triplets_and_particles() {
    let cfg = demo_config();
    let frame = CpuSimulation::new(&cfg, 7).engine_state();
    let (species, pairs, triplets) =
        build_tables(&cfg, None, &frame).expect("valid demo tables should pass");
    assert_eq!(species.len(), 1);
    assert_eq!(pairs.len(), 1);

    // Reject empty species table or mismatched pair table size.
    assert!(validate_tables(&cfg, &[], &pairs, &triplets, &frame).is_err());
    assert!(validate_tables(&cfg, &species, &[], &triplets, &frame).is_err());

    // Reject particle with out-of-bounds type_id.
    let mut bad_type = frame.clone();
    bad_type.particles[0].meta[0] = 99;
    assert!(validate_tables(&cfg, &species, &pairs, &triplets, &bad_type).is_err());

    // Reject particle with non-positive inverse mass.
    let mut bad_mass = frame.clone();
    bad_mass.particles[0].vel_inv_mass[3] = 0.0;
    assert!(validate_tables(&cfg, &species, &pairs, &triplets, &bad_mass).is_err());

    // Reject particle with non-finite position or velocity.
    let mut bad_pos = frame.clone();
    bad_pos.particles[0].pos_radius[0] = f32::NAN;
    assert!(validate_tables(&cfg, &species, &pairs, &triplets, &bad_pos).is_err());

    let mut bad_vel = frame.clone();
    bad_vel.particles[0].vel_inv_mass[1] = f32::INFINITY;
    assert!(validate_tables(&cfg, &species, &pairs, &triplets, &bad_vel).is_err());
}

#[test]
fn plan_team_selection_and_specializations() {
    let cfg = demo_config();
    let mut u = cfg.to_gpu_uniforms(0, 0);
    let mut species = cfg.to_gpu_species();
    let mut pairs = cfg.try_to_gpu_pair_table().unwrap();

    // Small simple shifted-force LJ system -> Lj16.
    u.counts[0] = 216;
    let plan = Plan::with_team_override(&cfg, &u, &species, &pairs, None);
    assert_eq!(plan.force, Kernel::Lj16);
    assert_eq!(plan.team, 16);
    assert!(!plan.metal);
    assert!(!plan.has_reactions);
    assert!(plan.barostat.is_none());
    assert!(plan.reusable(&cfg, &u));

    // Medium count -> Lj8; large count -> Lj4.
    u.counts[0] = 2048;
    assert_eq!(
        Plan::with_team_override(&cfg, &u, &species, &pairs, None).force,
        Kernel::Lj8
    );
    u.counts[0] = 8192;
    assert_eq!(
        Plan::with_team_override(&cfg, &u, &species, &pairs, None).force,
        Kernel::Lj4
    );

    // Explicit team overrides.
    assert_eq!(Plan::select_team(true, 216, Some("1")), (Kernel::Lj1, 1));
    assert_eq!(Plan::select_team(true, 216, Some("4")), (Kernel::Lj4, 4));
    assert_eq!(Plan::select_team(true, 216, Some("8")), (Kernel::Lj8, 8));
    assert_eq!(Plan::select_team(true, 216, Some("16")), (Kernel::Lj16, 16));
    assert_eq!(
        Plan::select_team(false, 216, Some("16")),
        (Kernel::General, 1)
    );

    // Individual species force flag disables fluid specialization.
    species[0].convert_meta[1] = INDIV_GRAVITY as i32;
    let general = Plan::with_team_override(&cfg, &u, &species, &pairs, None);
    assert_eq!(general.force, Kernel::General);
    assert_eq!(general.team, 1);
    species[0].convert_meta[1] = 0;

    // Non-LJ pair flag disables fluid specialization; Sutton-Chen marks `metal`.
    pairs[0].meta[0] = PAIR_MORSE;
    assert_eq!(
        Plan::with_team_override(&cfg, &u, &species, &pairs, None).force,
        Kernel::General
    );
    pairs[0].meta[0] = PAIR_SUTTON_CHEN;
    let metal_plan = Plan::with_team_override(&cfg, &u, &species, &pairs, None);
    assert_eq!(metal_plan.force, Kernel::General);
    assert!(metal_plan.metal);
    pairs[0].meta[0] = PAIR_LENNARD_JONES;

    // Non-periodic boundary or legacy unshifted LJ disables fluid specialization.
    u.counts[3] = 1;
    assert_eq!(
        Plan::with_team_override(&cfg, &u, &species, &pairs, None).force,
        Kernel::General
    );
    u.counts[3] = 0;
    pairs[0].harm_gauss[2] = 0.0;
    assert_eq!(
        Plan::with_team_override(&cfg, &u, &species, &pairs, None).force,
        Kernel::General
    );
}

#[test]
fn fire_move_updates_uniforms_and_advances_fire_controller() {
    let mut cfg = demo_config();
    cfg.simulation.integrator = hive_core::IntegratorMode::Fire;
    let mut frame = CpuSimulation::new(&cfg, 11).engine_state();
    frame.particles[0].force_pot = [1.5, -0.5, 0.25, 0.0];
    frame.particles[0].vel_inv_mass = [0.2, -0.1, 0.05, 1.0];

    let mut u = cfg.to_gpu_uniforms(0, 0);
    let before_evals = frame.dynamics.fire.evaluations;
    fire_move(&mut frame, &cfg, &mut u);

    assert_eq!(frame.dynamics.fire.evaluations, before_evals + 1);
    assert!(u.dynamics.iter().all(|v| v.is_finite()));
    assert!(u.dynamics[2] > 0.0, "FIRE timestep should be positive");
    assert!(
        u.thermo_params[2] > 0.0 && u.thermo_params[2].is_finite(),
        "FIRE max_step cap should be positive and finite"
    );
}

#[test]
fn waves_from_plan_handles_none_and_ewald_table() {
    let size = BoxSize {
        width: 12.0,
        height: 12.0,
        depth: 12.0,
    };
    assert!(waves_from_plan(None, true, size).is_empty());

    let salt_yaml = include_str!("../../../../../../../tools/examples/molten-salt.yml");
    let cfg = parse_yaml_config(salt_yaml).expect("molten-salt example must parse");
    let plan = EwaldPlan::for_config(&cfg)
        .expect("ewald plan construction should succeed")
        .expect("molten-salt should produce an Ewald plan");
    let table = waves_from_plan(
        Some(&plan),
        cfg.simulation.three_dimensions,
        cfg.simulation.size,
    );
    assert_eq!(table.len(), plan.vectors().len());
    assert!(!table.is_empty());
    for w in &table {
        assert!(
            [w.x, w.y, w.z, w.energy, w.virial, w.self_e, w.self_v]
                .iter()
                .all(|v| v.is_finite()),
            "wave record contains non-finite values: {w:?}"
        );
        assert_eq!(w.pad, 0.0);
    }
}

#[test]
fn session_cache_handles_waiting_cancel_timeout_disconnect_and_error() {
    let mut cache = Cache::default();
    assert!(!cache.is_ready());
    assert!(!cache.is_waiting());

    // Pending channel stays waiting and returns Ok(false).
    let (_tx_pending, rx_pending) = mpsc::sync_channel(1);
    cache.set_waiting(rx_pending, Instant::now());
    assert!(cache.is_waiting());
    assert!(!cache
        .prepare()
        .expect("pending init should return Ok(false)"));
    assert!(cache.is_waiting());

    // Cancel clears waiting state.
    cache.cancel();
    assert!(!cache.is_waiting());

    // Timed-out channel returns timeout error and clears waiting state.
    let (_tx_timeout, rx_timeout) = mpsc::sync_channel(1);
    cache.set_waiting(rx_timeout, Instant::now() - Duration::from_secs(60));
    let err = cache.prepare().unwrap_err();
    assert!(
        err.to_string().contains("timed out"),
        "unexpected timeout error: {err:#}"
    );
    assert!(!cache.is_waiting());

    // Disconnected sender returns stopped error.
    let (tx_drop, rx_drop) = mpsc::sync_channel(1);
    drop(tx_drop);
    cache.set_waiting(rx_drop, Instant::now());
    let err = cache.prepare().unwrap_err();
    assert!(
        err.to_string().contains("stopped"),
        "unexpected disconnect error: {err:#}"
    );
    assert!(!cache.is_waiting());

    // Propagates initialization error from background thread.
    let (tx_err, rx_err) = mpsc::sync_channel(1);
    tx_err
        .send(Err(anyhow::anyhow!("simulated driver load failure")))
        .unwrap();
    cache.set_waiting(rx_err, Instant::now());
    let err = cache.prepare().unwrap_err();
    assert!(
        err.to_string().contains("simulated driver load failure"),
        "unexpected propagated error: {err:#}"
    );
    assert!(!cache.is_waiting());
}

#[test]
fn typed_device_ptr_null_and_offset_cast_checks() {
    let null_ptr = CuDevicePtr::<[u32; 4]>::null();
    assert!(null_ptr.is_null());
    let shifted = null_ptr.offset_cast::<ParticleGpu>(5).unwrap();
    assert!(!shifted.is_null());
    assert!(null_ptr.offset_cast::<ParticleGpu>(usize::MAX).is_err());
}
