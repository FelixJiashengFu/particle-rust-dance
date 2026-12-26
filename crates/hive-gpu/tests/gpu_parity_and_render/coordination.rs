//! The scalar energy and strain derivatives are checked in hive-core/tests/coordination.rs.
use hive_core::{
    ensure_valid_config, parse_yaml_config, CpuSimulation, ParticleSnapshot, SimulationConfig,
};
use hive_gpu::GpuSimulation;

fn mixture(three: bool) -> SimulationConfig {
    let cfg = parse_yaml_config(&format!(r"
simulation:
  count: {}
  threeDimensions: {three}
  initialLattice: true
  boundary: periodic
  size: {{ width: 8.7, height: 8.7, depth: 8.7 }}
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.4
  targetVelocity: 1.2
  minGridSize: 2.5
  cutoffR: 2.0
  cutoffD: 0.5
  dT: 0.001
particles:
  A: {{ mass: 1, radius: 0.35, distribution: 2 }}
  B: {{ mass: 2, radius: 0.4, distribution: 1 }}
  C: {{ mass: 1, radius: 0.35, distribution: 1 }}
interactions:
  tersoff_conservative:
    A-A: {{ A: 40, B: 12, lambda1: 2.8, lambda2: 1.3, beta: 0.65, n: 2 }}
    A-B: {{ A: 31, B: 9, lambda1: 2.2, lambda2: 1.7, beta: 0.43, n: 1.4, cutoffR: 1.5, cutoffD: 0.3 }}
  gaussian:
    B-B: {{ A: 0.35, sigma: 0.30, r0: 0.1 }}
", if three {216} else {36})).unwrap();
    ensure_valid_config(&cfg).unwrap();
    cfg
}

fn compare_forces(cpu: &ParticleSnapshot, gpu: &ParticleSnapshot) {
    let mut net = [0.0f64; 3];
    let mut spectator = 0.0_f32;
    for (i, id) in gpu.orig_ids.iter().enumerate() {
        let j = cpu.orig_ids.iter().position(|k| k == id).unwrap();
        assert_eq!(cpu.types[j], gpu.types[i]);
        assert!((cpu.potential_energies[j] - gpu.potential_energies[i]).abs() < 2e-4);
        for (k, sum) in net.iter_mut().enumerate() {
            let value = gpu.forces[i][k];
            *sum += f64::from(value);
            assert!(
                (value - cpu.forces[j][k]).abs() < 4e-4,
                "force for {id} axis {k}: {value} vs {}",
                cpu.forces[j][k]
            );
            if gpu.types[i] == 2 {
                spectator = spectator.max(value.abs());
            }
        }
    }
    assert!(net.iter().all(|f| f.abs() < 1e-4), "net force {net:?}");
    assert!(
        spectator > 1e-3,
        "species C must experience the coordination force"
    );
}

fn compare_stress(cpu: &CpuSimulation, gpu: &mut GpuSimulation) {
    let a = cpu.pressure_tensor();
    let b = gpu.pressure_tensor().unwrap();
    for (x, y) in a.0.iter().zip(b.0) {
        assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
    }
}

#[test]
fn conservative_coordination_survives_reload_upload_and_checkpoint() {
    let mut gpu = GpuSimulation::new_headless(&mixture(true), 7).unwrap();
    for three in [true, false] {
        let mut cfg = mixture(three);
        cfg.simulation.compensated_drift = !three;
        gpu.reload_config(&cfg, 7).unwrap();
        let mut cpu = CpuSimulation::new(&cfg, 7);
        for n in [0, 8, 13] {
            cpu.step(n);
            gpu.step(n);
            compare_forces(&cpu.snapshot(), &gpu.readback_snapshot().unwrap());
            compare_stress(&cpu, &mut gpu);
            let stats = gpu.readback_stats().unwrap();
            assert!((stats.sum_virial - cpu.stats().sum_virial).abs() < 0.003);
        }
        let checkpoint = gpu.engine_state().unwrap();
        let before = gpu.pressure_tensor().unwrap();
        gpu.step(12);
        let expected = gpu.engine_state().unwrap();
        gpu.restore_engine_state(&checkpoint).unwrap();
        assert_eq!(gpu.pressure_tensor().unwrap(), before);
        gpu.step(12);
        assert!(gpu.engine_state().unwrap().to_bytes() == expected.to_bytes());

        let mut frame = cpu.snapshot();
        frame.local_counts.fill(0.0);
        gpu.upload_snapshot(&frame).unwrap();
        compare_stress(&cpu, &mut gpu);
        gpu.step(1);
        cpu.step(1);
        compare_forces(&cpu.snapshot(), &gpu.readback_snapshot().unwrap());
    }
}

#[test]
fn a_conversion_refreshes_the_response_before_the_next_kick() {
    let mut cfg = mixture(true);
    cfg.simulation.conversion_rate = 1;
    cfg.particles[1].def.convert_to = Some(hive_core::ConversionDef {
        target_type: "A".to_owned(),
        chance: 1.0,
    });
    let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 7);
    assert!(cpu.snapshot().types.contains(&1));
    gpu.step(1);
    cpu.step(1);
    let snap = gpu.readback_snapshot().unwrap();
    assert!(!snap.types.contains(&1));
    let independent = CpuSimulation::from_snapshot(&cfg, &snap, 7).unwrap();
    compare_forces(&independent.snapshot(), &snap);
    compare_forces(&cpu.snapshot(), &snap);
    compare_stress(&independent, &mut gpu);
}
