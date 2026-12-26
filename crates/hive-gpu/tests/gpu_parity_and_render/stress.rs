use hive_core::{parse_yaml_config, CpuSimulation, PressureTensor, SimulationConfig};
use hive_gpu::GpuSimulation;

fn config(forces: &str, three_dimensions: bool) -> SimulationConfig {
    let (count, edge) = if three_dimensions {
        (512, 8.8)
    } else {
        (144, 13.2)
    };
    parse_yaml_config(&format!(
        "simulation:\n  count: {count}\n  dT: 0.001\n  boundary: Periodic\n  integrator: VelocityVerlet\n  thermostat: None\n  threeDimensions: {three_dimensions}\n  minGridSize: 2.5\n  initTemperature: 1.2\n  initialLattice: true\n  cutoffR: 2.0\n  cutoffD: 0.3\n  size: {{ width: {edge}, height: {edge}, depth: {edge} }}\nparticles:\n  A: {{ mass: 1.0, distribution: 1.0 }}\n  B: {{ mass: 2.5, distribution: 1.0 }}\n{forces}"
    ))
    .expect("yaml")
}

const FORCES: [(&str, &str); 5] = [
    ("ideal gas", ""),
    ("mixture", "interactions:\n  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n    A-B: { sigma: 0.9, epsilon: 1.3, shiftedForceCutoff: 2.2 }\n  yukawa:\n    B-B: { strength: 2.0, kappa: 1.1, cutoff: 2.4 }\n"),
    ("soft pairs", "interactions:\n  morse:\n    A-B: { De: 1.0, a: 6.0, re: 1.1 }\n  gaussian:\n    A-A: { A: 2.0, sigma: 0.6, r0: 0.0 }\n  wca:\n    B-B: { sigma: 1.0, epsilon: 1.0 }\n"),
    ("Stillinger-Weber", "interactions:\n  stillinger_weber:\n    global: { epsilon: 1.0, sigma: 1.0, a: 1.8, lambda: 21.0, gamma: 1.2, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0 }\n"),
    ("Tersoff", "interactions:\n  tersoff_simple:\n    A-A: { A: 40.0, B: 12.0, lambda1: 2.8, lambda2: 1.3, beta: 0.4, n: 1.2, cutoffR: 2.0, cutoffD: 0.3 }\n    A-B: { A: 35.0, B: 10.0, lambda1: 2.6, lambda2: 1.2, beta: 0.3, n: 1.0, cutoffR: 2.0, cutoffD: 0.3 }\n"),
];

fn assert_close(actual: &PressureTensor, expected: &PressureTensor, tolerance: f64, label: &str) {
    let scale = expected.0.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3, "{label}: {expected:?}");
    for (a, b) in actual.0.iter().zip(&expected.0) {
        assert!(
            (a - b).abs() < tolerance * scale,
            "{label}: {actual:?} against {expected:?}"
        );
    }
}

/// The CPU tensor is checked against strain derivatives of the energy in `hive-core`.
#[test]
fn gpu_tensor_matches_the_cpu_for_every_kind_of_force() {
    for (name, forces) in FORCES {
        for three_dimensions in [true, false] {
            let label = format!("{name}, 3D {three_dimensions}");
            let cfg = config(forces, three_dimensions);
            let mut cpu = CpuSimulation::new(&cfg, 4);
            let mut gpu = GpuSimulation::new_headless(&cfg, 4).expect("GPU");
            assert_close(
                &gpu.pressure_tensor().expect("tensor"),
                &cpu.pressure_tensor(),
                1e-4,
                &format!("{label}, start"),
            );
            cpu.step(40);
            gpu.step(40);
            let tensor = gpu.pressure_tensor().expect("tensor");
            assert_close(&tensor, &cpu.pressure_tensor(), 2e-3, &label);

            let stats = gpu.readback_stats().expect("stats");
            let s = &cfg.simulation;
            let dims = if three_dimensions { 3.0 } else { 2.0 };
            let scalar = f64::from(2.0f32.mul_add(stats.sum_ke, stats.sum_virial))
                / (dims * s.size.volume_f64(three_dimensions));
            let mean = tensor.mean(three_dimensions);
            assert!(
                (mean - scalar).abs() < 1e-4 * scalar.abs().max(1.0),
                "{label}: {mean} {scalar}"
            );
        }
    }
}

#[test]
fn smooth_switches_match_forces_energy_and_pressure_on_both_backends() {
    let terms = [
        ("morse", "De: 1, a: 2, re: 1"),
        ("lennardJones", "sigma: 1, epsilon: 1"),
        ("yukawa", "strength: 1.5, kappa: 0.5"),
        ("gaussian", "A: 1, sigma: 0.5, r0: 1"),
        ("harmonic", "k: 2, r0: 1"),
        ("mie", "sigma: 1, epsilon: 1, n: 8, m: 4"),
        ("buckingham", "A: 160, B: 4, C: 0.25, r_min: 0.5"),
    ];
    let mut gpu = GpuSimulation::new_headless(&config("", true), 11).unwrap();
    for (kind, params) in terms {
        // Preserve the A-B WCA term independently of the new profile.
        let rules=format!("interactions:\n  wca:\n    A-B: {{ sigma: 1.05, epsilon: 0.02 }}\n  {kind}:\n    A-B: {{ {params}, switchOn: 1, switchOff: 2.4 }}\n");
        let cfg = config(&rules, true);
        hive_core::ensure_valid_config(&cfg).unwrap();
        gpu.reload_config(&cfg, 11).unwrap();
        let mut cpu = CpuSimulation::new(&cfg, 11);
        for steps in [0, 3] {
            gpu.step(steps);
            cpu.step(steps);
            let (actual, stats) = gpu.readback_snapshot_with_stats().unwrap();
            let expected = cpu.snapshot();
            let mut positions = vec![0; expected.len()];
            for (i, &id) in expected.orig_ids.iter().enumerate() {
                positions[id as usize] = i;
            }
            for (i, &id) in actual.orig_ids.iter().enumerate() {
                let j = positions[id as usize];
                for (f, g) in actual.forces[i].iter().zip(expected.forces[j]) {
                    assert!(
                        (f - g).abs() < 2e-4 * g.abs().max(1.0),
                        "{kind} atom {id}: {f} vs {g}"
                    );
                }
                assert!(
                    (actual.potential_energies[i] - expected.potential_energies[j]).abs() < 5e-5,
                    "{kind}"
                );
            }
            let cpu_stats = cpu.stats();
            assert!(
                (stats.sum_virial - cpu_stats.sum_virial).abs()
                    < 2e-4 * cpu_stats.sum_virial.abs().max(10.0),
                "{kind}"
            );
            assert_close(
                &gpu.pressure_tensor().unwrap(),
                &cpu.pressure_tensor(),
                2e-4,
                kind,
            );
        }
    }
}

#[test]
fn recorded_series_equals_single_samples_and_leaves_the_run_unchanged() {
    for (name, forces) in [FORCES[1], FORCES[3]] {
        let cfg = config(forces, true);
        let mut recorded = GpuSimulation::new_headless(&cfg, 9).expect("GPU");
        let mut stepped = GpuSimulation::new_headless(&cfg, 9).expect("GPU");
        recorded.step(3);
        stepped.step(3);
        // More than one batch of 64 steps, starting off the sampling grid.
        let mut series = Vec::new();
        recorded
            .step_recording_stress(150, 7, &mut series)
            .expect("series");
        let mut expected = Vec::new();
        for step in 4..=153 {
            stepped.step(1);
            if step % 7 == 0 {
                expected.push(stepped.pressure_tensor().expect("tensor"));
            }
        }
        assert_eq!(series.len(), 21);
        assert_eq!(series.len(), expected.len());
        for (index, (a, b)) in series.iter().zip(&expected).enumerate() {
            assert_close(a, b, 1e-5, &format!("{name}, sample {index}"));
        }
        let (a, b) = (
            recorded.readback_snapshot().expect("snapshot"),
            stepped.readback_snapshot().expect("snapshot"),
        );
        // The order of particles inside a cell varies between runs, and with it the rounding.
        assert_eq!(a.step, b.step);
        for (p, q) in a.positions.iter().zip(&b.positions) {
            let d = a.min_image_delta(*p, *q);
            assert!(d.iter().all(|v| v.abs() < 1e-4), "{p:?} {q:?}");
        }
    }
}

#[test]
fn crowded_bond_lists_include_cached_and_uncached_arms_in_the_tensor_and_series() {
    let mut cfg = config(FORCES[3].1, true);
    for edge in [
        &mut cfg.simulation.size.width,
        &mut cfg.simulation.size.height,
        &mut cfg.simulation.size.depth,
    ] {
        *edge = 5.0;
    }
    // At this spacing, even the |r| <= 2 lattice shells contain 32 bonds.
    // The next two shells must also contribute, including pairs of two uncached arms.
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).expect("GPU");
    let mut cpu = CpuSimulation::new(&cfg, 1);
    let frame = cpu.snapshot();
    let neighbors = frame.positions[1..]
        .iter()
        .filter(|&&p| {
            frame
                .min_image_delta(p, frame.positions[0])
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                < 1.8 * 1.8
        })
        .count();
    assert!(neighbors > 34, "the test needs a pair of uncached arms");
    assert_close(
        &gpu.pressure_tensor().unwrap(),
        &cpu.pressure_tensor(),
        3e-5,
        "crowded",
    );
    let (mut a, mut b) = (Vec::new(), Vec::new());
    gpu.step_recording_stress(4, 2, &mut a).unwrap();
    cpu.step_recording_stress(4, 2, &mut b);
    assert_eq!(a.len(), 2);
    for (p, q) in a.iter().zip(b) {
        assert_close(p, &q, 5e-5, "moving dense sample");
    }
}
