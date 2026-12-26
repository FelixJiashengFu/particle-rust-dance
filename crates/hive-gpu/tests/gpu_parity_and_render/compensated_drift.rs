use hive_core::{parse_yaml_config, BoundaryMode, CpuSimulation, EngineState, IntegratorMode};
use hive_gpu::GpuSimulation;

const EXAMPLE: &str = include_str!("../../../../tools/examples/compensated-drift.yml");

#[test]
fn nearly_opposite_morse_repulsions_preserve_the_small_net_force() {
    use hive_core::force_check::{check, Outcome, Settings};
    let mut cfg = parse_yaml_config(include_str!(
        "../../../../tools/examples/finite-range/10_benchmark_100k.yml"
    ))
    .unwrap();
    cfg.simulation.count = 0;
    cfg.simulation.size.width = 250.0;
    cfg.simulation.size.height = 250.0;
    let mut gpu = GpuSimulation::new_headless_with_capacity(&cfg, 42, 300).unwrap();
    let offsets = [(2., 1.), (1., 2.), (1.5, 2.), (1., 2.5), (2.25, 1.25)];
    for i in 0..100 {
        let x = 12.0 + 25.0 * (i % 10) as f32;
        let y = 12.0 + 25.0 * (i / 10) as f32;
        let (dx, dy) = offsets[i % offsets.len()];
        let shift = (1 + i / 5) as f32 / 16384.;
        for pos in [
            [x, y, 0.],
            [x - dx, y - dy - shift, 0.],
            [x + dx, y + dy, 0.],
        ] {
            gpu.spawn_particle(0, pos, [0.0; 3]);
        }
    }
    cfg.simulation.count = 300;
    let frame = gpu.readback_snapshot().unwrap();
    gpu.restart_from_snapshot(&cfg, &frame, 42).unwrap();
    let cpu = CpuSimulation::from_snapshot(&cfg, &frame, 42).unwrap();
    let mut references = Vec::new();
    for (name, snapshot, stats, tensor) in [
        ("CPU", cpu.snapshot(), cpu.stats(), cpu.pressure_tensor()),
        (
            "GPU",
            gpu.readback_snapshot().unwrap(),
            gpu.readback_stats().unwrap(),
            gpu.pressure_tensor().unwrap(),
        ),
    ] {
        let settings = Settings {
            sample: 300,
            ..Default::default()
        };
        let result = check(&cfg, &snapshot, &stats, Some(tensor), settings).unwrap();
        let centers: Vec<_> = result
            .atoms
            .iter()
            .step_by(3)
            .flat_map(|a| &a.force)
            .collect();
        let rms = (centers
            .iter()
            .map(|f| f.absolute_error.powi(2))
            .sum::<f64>()
            / 200.0)
            .sqrt();
        let worst = centers
            .iter()
            .max_by(|a, b| {
                (a.absolute_error / a.tolerance).total_cmp(&(b.absolute_error / b.tolerance))
            })
            .unwrap();
        let missed = centers
            .iter()
            .filter(|f| f.outcome != Outcome::Pass)
            .count();
        eprintln!("{name} cancellation: misses {missed}, rms {rms}, worst {worst:?}");
        references.push(centers.iter().map(|f| f.reference).collect::<Vec<_>>());
        assert_eq!(centers.len(), 200);
        assert_eq!(result.outcome, Outcome::Pass, "{name} {worst:?}");
    }
    assert_eq!(references[0], references[1]);
}

#[test]
fn residuals_survive_spawns_rebinning_and_exact_restart() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.count = 0;
    let mut gpu = GpuSimulation::new_headless_with_capacity(&cfg, 42, 2).unwrap();
    gpu.spawn_particle(0, [8192.0, 12000.0, 15360.0], [1.0, -1.0, 0.5]);
    gpu.step(5);
    let saved = gpu.engine_state().unwrap();
    assert_eq!(saved.aux.len(), 3);
    assert_eq!(saved.aux[1].unwrapped_local[0], cfg.simulation.dt);
    gpu.spawn_particle(0, [0.0, 32767.875, 1.0], [-1.0, 1.0, 0.0]);
    gpu.spawn_particle(0, [32767.875, 0.0, 2.0], [1.0, -1.0, 0.0]);
    gpu.ensure_local_count();
    gpu.step(13);
    let state = EngineState::from_bytes(&gpu.engine_state().unwrap().to_bytes()).unwrap();
    gpu.step(1011);
    let snap = gpu.readback_snapshot().unwrap();
    let idx = |id| snap.orig_ids.iter().position(|j| *j == id).unwrap();
    assert_eq!(snap.positions[idx(0)], [8192.251, 11999.749, 15360.126]);
    assert_eq!(snap.positions[idx(1)], [32767.75, 0.125, 1.0]);
    assert_eq!(snap.positions[idx(2)], [0.125, 32767.75, 2.0]);
    assert_eq!(snap.unwrapped_positions[idx(1)], [-0.25, 32768.125, 1.0]);
    let expected = gpu.engine_state().unwrap().to_bytes();
    gpu.restore_engine_state(&state).unwrap();
    gpu.step(1011);
    assert_eq!(gpu.engine_state().unwrap().to_bytes(), expected);
    cfg.simulation.count = 3;
    cfg.simulation.compensated_drift = false;
    gpu.reload_config(&cfg, 42).unwrap();
    assert!(gpu.restore_engine_state(&state).is_err());
    assert_eq!(gpu.engine_state().unwrap().aux.len(), 3);
    cfg.simulation.compensated_drift = true;
    gpu.reload_config(&cfg, 42).unwrap();
    gpu.upload_snapshot(&snap).unwrap();
    let replaced = gpu.engine_state().unwrap();
    assert_eq!(replaced.aux.len(), 9);
    assert!(replaced.aux[3..]
        .iter()
        .all(|a| a.unwrapped_local == [0.0; 4]));
}

#[test]
fn growing_an_already_full_buffer_keeps_every_residual() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.count = 64;
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    let cap = gpu.particle_cap();
    assert_eq!(cap, 64);
    let mut snapshot = gpu.readback_snapshot().unwrap();
    for (i, v) in snapshot.velocities.iter_mut().enumerate() {
        *v = [1.0, 0.01 * i as f32, -1.0];
    }
    gpu.restart_from_snapshot(&cfg, &snapshot, 42).unwrap();
    gpu.step(5);
    let before = gpu.engine_state().unwrap();
    let residuals = &before.aux[cap..];
    assert!(residuals.iter().any(|r| r.unwrapped_local != [0.0; 4]));
    gpu.spawn_particle(0, [4.0, 8.0, 16.0], [1.0; 3]);
    assert!(gpu.particle_cap() > cap);
    let after = gpu.engine_state().unwrap();
    assert_eq!(after.aux.len(), 3 * (cap + 1));
    for (a, b) in residuals.iter().zip(&after.aux[cap + 1..]) {
        assert_eq!(a.unwrapped_local, b.unwrapped_local);
    }
    assert!(after.aux[3 * cap + 1..]
        .iter()
        .all(|a| a.unwrapped_local == [0.0; 4]));
}

#[test]
fn small_periodic_gap_in_a_large_box_matches_the_force_and_strain_reference() {
    let cfg = parse_yaml_config(
        &(EXAMPLE.replace("count: 1", "count: 0")
            + "\ninteractions:\n  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 3 }\n"),
    )
    .unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    gpu.spawn_particle(0, [0.2166, 1500., 1.0], [0.0; 3]);
    gpu.spawn_particle(0, [32767.0, 1500., 1.0], [0.0; 3]);
    let start = gpu.readback_snapshot().unwrap();
    gpu.restart_from_snapshot(&cfg, &start, 42).unwrap();
    let cpu = CpuSimulation::from_snapshot(&cfg, &start, 42).unwrap();
    for (frame, stats, tensor) in [
        (
            gpu.readback_snapshot().unwrap(),
            gpu.readback_stats().unwrap(),
            gpu.pressure_tensor().unwrap(),
        ),
        (cpu.snapshot(), cpu.stats(), cpu.pressure_tensor()),
    ] {
        use hive_core::force_check::{check, Outcome, Settings};
        let result = check(&cfg, &frame, &stats, Some(tensor), Settings::default()).unwrap();
        assert_eq!(result.outcome, Outcome::Pass, "{result:#?}");
        assert!(result.max_force_error < 2e-6);
        for (i, &id) in frame.orig_ids.iter().enumerate() {
            let expected = if id == 0 { -0.4332 } else { 0.4332 };
            assert!((frame.forces[i][0] - expected).abs() < 2e-6);
        }
    }
}

#[test]
fn compensated_free_flight_matches_cpu_with_each_boundary() {
    let mut cfg = parse_yaml_config(EXAMPLE).unwrap();
    cfg.simulation.count = 0;
    cfg.simulation.langevin_gamma = 0.0;
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    for boundary in [
        BoundaryMode::Periodic,
        BoundaryMode::SoftWall,
        BoundaryMode::Reflect,
    ] {
        for integrator in [IntegratorMode::Langevin, IntegratorMode::VelocityVerlet] {
            cfg.simulation.boundary = boundary;
            cfg.simulation.integrator = integrator;
            cfg.simulation.three_dimensions = integrator == IntegratorMode::VelocityVerlet;
            gpu.reload_config(&cfg, 42).unwrap();
            gpu.spawn_particle(0, [8192.0, 12000.0, 15360.0], [1.0, -1.0, 0.5]);
            gpu.step(1);
            let mut cpu =
                CpuSimulation::from_snapshot(&cfg, &gpu.readback_snapshot().unwrap(), 42).unwrap();
            cpu.restore_engine_state(&gpu.engine_state().unwrap())
                .unwrap();
            gpu.step(1023);
            cpu.step(1023);
            let snap = gpu.readback_snapshot().unwrap();
            assert_eq!(snap.positions, cpu.snapshot().positions);
            assert_eq!(snap.unwrapped_positions, cpu.snapshot().unwrapped_positions);
            assert_eq!(snap.positions[0][0], 8192.25);
            assert_eq!(snap.positions[0][1], 11999.75);
        }
    }
}
