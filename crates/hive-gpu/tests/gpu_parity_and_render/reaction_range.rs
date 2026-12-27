//! A chemical cutoff can extend beyond the force grid's immediate neighbors.
use hive_core::{parse_yaml_config, CpuSimulation};
use hive_gpu::GpuSimulation;

#[test]
fn reaction_cutoff_spans_multiple_force_cells() {
    // First rule is deliberately short. The second reaches across two or three cells.
    let yaml = r"
simulation:
  count: 0
  size: { width: 12, height: 10, depth: 16 }
  minGridSize: 2
  conversionRate: 1
  thermostat: none
  integrator: velocityVerlet
particles:
  A: { mass: 1, distribution: 1 }
  B: { mass: 1, distribution: 1 }
reactions:
  - { reactants: [B, B], products: [A, A], cutoff: 1, probability: 1 }
  - { reactants: [A, A], products: [B, B], cutoff: 4.5, probability: 1 }
";
    let mut cfg = parse_yaml_config(yaml).unwrap();
    let cases = [
        ("periodic", false, [0.1, 2., 0.], [7.8, 2., 0.], 1),
        ("reflect", false, [0.1, 2., 0.], [7.8, 2., 0.], 0),
        ("reflect", true, [1., 2., 1.9], [1., 2., 6.1], 1),
        ("periodic", true, [1., 2., 1.9], [1., 2., 6.5], 0),
    ];
    for (boundary, is_3d, a, b, product) in cases {
        cfg.simulation.boundary = if boundary == "periodic" {
            hive_core::BoundaryMode::Periodic
        } else {
            hive_core::BoundaryMode::Reflect
        };
        cfg.simulation.three_dimensions = is_3d;
        let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();
        gpu.spawn_particle(0, a, [0.; 3]);
        gpu.spawn_particle(0, b, [0.; 3]);
        let frame = gpu.readback_snapshot().unwrap();
        let mut cpu = CpuSimulation::from_snapshot(&cfg, &frame, 7).unwrap();
        gpu.step(1);
        cpu.step(1);
        let cpu_types = cpu.snapshot().types;
        let gpu_types = gpu.readback_snapshot().unwrap().types;
        assert_eq!(
            [cpu_types, gpu_types],
            [vec![product; 2], vec![product; 2]],
            "{boundary} 3D={is_3d}"
        );
    }
}
