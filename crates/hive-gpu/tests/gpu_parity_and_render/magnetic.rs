use hive_core::{parse_yaml_config, CpuSimulation, IntegratorMode};
use hive_gpu::GpuSimulation;

const ORBIT: &str = include_str!("../../../../tools/examples/cyclotron.yml");

#[test]
fn midpoint_rotation_keeps_the_orbit_and_reports_the_current_force() {
    let mut cfg = parse_yaml_config(ORBIT).unwrap();
    cfg.simulation.count = 0;
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    gpu.spawn_particle(0, [16.0; 3], [1.0, 0.0, 0.0]);
    gpu.step(10_000);
    let (frame, stats) = gpu.readback_snapshot_with_stats().unwrap();
    assert!((stats.sum_ke - 0.5).abs() < 3e-5);
    let [x, y, _] = frame.positions[0];
    assert!(((x - 16.).hypot(y - 15.5) - 0.5).abs() < 4e-5);
    let [vx, vy, _] = frame.velocities[0];
    let theta = 20_000.0 * f64::from(cfg.simulation.dt).atan();
    assert!((theta.cos() - f64::from(vx)).abs() < 3e-5);
    assert!((theta.sin() + f64::from(vy)).abs() < 3e-5);
    assert_eq!(frame.forces[0], [2.0 * vy, -2.0 * vx, 0.0]);
    let state = gpu.engine_state().unwrap();
    gpu.step(201);
    let next = gpu.engine_state().unwrap().to_bytes();
    gpu.restore_engine_state(&state).unwrap();
    gpu.step(201);
    assert_eq!(next, gpu.engine_state().unwrap().to_bytes());
    gpu.upload_snapshot(&frame).unwrap();
    assert_eq!(frame.forces, gpu.readback_snapshot().unwrap().forces);
}

#[test]
fn tilted_fields_mixed_species_and_half_drifts_match_cpu() {
    let text = ORBIT
        .replace("count: 1", "count: 0")
        .replace(
            "interactions:",
            "  anion: { mass: 2, radius: 0.2, charge: -1 }\ninteractions:",
        )
        .replace("ion: { bx: 0, by: 0", "global: { bx: 1, by: -2")
        + "\n  harmonic_trap:\n    global: { k: 0.2, cx: 16, cy: 16, cz: 16 }\n";
    let mut cfg = parse_yaml_config(&text).unwrap();
    cfg.simulation.langevin_gamma = 0.;
    let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();
    for three in [true, false] {
        cfg.simulation.three_dimensions = three;
        for mode in [IntegratorMode::VelocityVerlet, IntegratorMode::Langevin] {
            cfg.simulation.integrator = mode;
            gpu.reload_config(&cfg, 7).unwrap();
            gpu.spawn_particle(0, [15., 16., 16.], [1., 0., 0.25]);
            gpu.spawn_particle(1, [16., 17., 16.], [0., 1., 0.125]);
            gpu.step(1);
            let initial = gpu.readback_snapshot().unwrap();
            let mut cpu = CpuSimulation::from_snapshot(&cfg, &initial, 7).unwrap();
            gpu.step(1000);
            cpu.step(1000);
            let (a, b) = (cpu.snapshot(), gpu.readback_snapshot().unwrap());
            for (i, id) in a.orig_ids.iter().enumerate() {
                let j = b.orig_ids.iter().position(|k| k == id).unwrap();
                for (x, y) in [
                    (a.velocities[i], b.velocities[j]),
                    (a.positions[i], b.positions[j]),
                    (a.forces[i], b.forces[j]),
                ] {
                    for (q, r) in x.into_iter().zip(y) {
                        assert!((q - r).abs() < 1e-4, "{mode:?} {three}D {x:?} vs {y:?}");
                    }
                }
            }
        }
    }
}
