//! Independent f64 energy, finite differences, stress and integration checks.
use glam::DVec3;
use hive_core::{
    ensure_valid_config, parse_yaml_config, serialize_yaml_config, AuxParticleGpu, CpuSimulation,
    ForceKind, ParticleGpu, SimulationConfig,
};

const EXAMPLE: &str = include_str!("../../../tools/examples/coordination.yml");
const POSITIONS: [[f32; 3]; 5] = [
    [3.0, 4.0, 4.0],
    [4.35, 4.3, 4.0],
    [5.0, 6.0, 4.1],
    [6.0, 4.0, 5.1],
    [3.1, 6.03, 4.17],
];

fn simulation(cfg: &SimulationConfig, types: [u32; 5], shift: f32) -> CpuSimulation {
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (id, [x, y, z]) in POSITIONS.into_iter().enumerate() {
        let x = (x + shift).rem_euclid(cfg.simulation.size.width);
        let z = if cfg.simulation.three_dimensions {
            z
        } else {
            0.0
        };
        particles.push(ParticleGpu {
            pos_radius: [x, y, z, 0.35],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            meta: [types[id], id as u32, u32::MAX, 0],
            ..Default::default()
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, y, z, 0.0],
        });
    }
    CpuSimulation::from_particles(cfg, particles, aux, 7)
}

fn weight(r: f64, center: f64, width: f64) -> f64 {
    let phase = ((r - center) / width).clamp(-1.0, 1.0);
    0.5 * (1.0 - (std::f64::consts::FRAC_PI_2 * phase).sin())
}

// The reference uses directed energies, without the symmetric order, force or
// spatial grid used by the engine. Atoms of type 2 contribute to z only.
fn energy(x: &[DVec3; 5], types: [u32; 5]) -> f64 {
    let mut total = 0.0;
    for (i, p) in x.iter().enumerate() {
        let z: f64 = x
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, q)| weight(p.distance(*q), 2.0, 0.5))
            .sum();
        for (j, q) in x.iter().enumerate() {
            if i == j {
                continue;
            }
            let r = p.distance(*q);
            let (a, b, l1, l2, beta, n, cut, width) = match (types[i], types[j]) {
                (0, 0) => (40., 12., 2.8, 1.3, 0.65, 2., 2., 0.5),
                (0, 1) | (1, 0) => (31., 9., 2.2, 1.7, 0.43, 1.4, 1.5, 0.3),
                _ => continue,
            };
            let order = (1.0 + (beta * z).powf(n)).powf(-0.5 / n);
            total +=
                0.5 * weight(r, cut, width) * (a * (-l1 * r).exp() - order * b * (-l2 * r).exp());
        }
    }
    total
}

fn mixed() -> String {
    EXAMPLE.replace("interactions:", "  B: { mass: 1 }\n  C: { mass: 1 }\ninteractions:")
        + "\n    A-B: { A: 31, B: 9, lambda1: 2.2, lambda2: 1.7, beta: 0.43, n: 1.4, cutoffR: 1.5, cutoffD: 0.3 }\n"
}

fn differential_checks(cfg: &SimulationConfig, types: [u32; 5], shift: f32) {
    let sim = simulation(cfg, types, shift);
    let snap = sim.snapshot();
    let three = cfg.simulation.three_dimensions;
    let pos = POSITIONS
        .map(|[x, y, z]| DVec3::new(x.into(), y.into(), if three { z.into() } else { 0.0 }));
    let h = 1e-5;
    let slope = |direction: [DVec3; 5]| {
        let at = |h: f64| energy(&std::array::from_fn(|i| pos[i] + h * direction[i]), types);
        (at(-h) - at(h)) / (2.0 * h)
    };
    let mut net = DVec3::ZERO;
    let mut torque = DVec3::ZERO;
    let mut max_error = 0f64;
    for (i, id) in snap.orig_ids.iter().enumerate() {
        let id = *id as usize;
        let force = DVec3::from_array(snap.forces[i].map(f64::from));
        net += force;
        torque += (pos[id] - pos[0]).cross(force);
        for d in 0..3 {
            let mut direction = [DVec3::ZERO; 5];
            direction[id][d] = 1.0;
            max_error = max_error.max((slope(direction) - force[d]).abs());
        }
        if types[id] == 2 {
            assert!(
                force.length() > 0.01,
                "a spectator responds to its effect on nearby bonds"
            );
        }
    }
    let stats = sim.stats();
    assert!((f64::from(stats.sum_pe) - energy(&pos, types)).abs() < 1e-5);
    assert!(max_error < 1.5e-5, "force error {max_error}");
    assert!(
        net.length() < 1e-6 && torque.length() < 5e-6,
        "net {net}, torque {torque}"
    );
    let stress = sim.pressure_tensor();
    let volume = cfg.simulation.size.volume_f64(three);
    for (k, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        .into_iter()
        .enumerate()
    {
        let direction = pos.map(|p| DVec3::AXES[a] * p[b]);
        let error = (slope(direction) - stress.0[k] * volume).abs();
        assert!(error < 3e-5, "tensor component {k}, error {error}");
    }
    assert!((slope(pos) - f64::from(stats.sum_virial)).abs() < 3e-5);
}

#[test]
fn forces_and_stress_are_energy_derivatives_including_across_periodic_faces() {
    for (yaml, types) in [(EXAMPLE.to_string(), [0; 5]), (mixed(), [0, 0, 1, 0, 2])] {
        let mut cfg = parse_yaml_config(&yaml).unwrap();
        for three in [true, false] {
            cfg.simulation.three_dimensions = three;
            for shift in [0.0, -4.0] {
                ensure_valid_config(&cfg).unwrap();
                differential_checks(&cfg, types, shift);
            }
        }
    }
}

#[test]
fn order_is_stable_for_high_powers() {
    for (beta, n) in [(0., 2.), (0.5, 1.), (20., 128.)] {
        let yaml = EXAMPLE.replace("beta: 0.65, n: 2", &format!("beta: {beta}, n: {n}"));
        let cfg = parse_yaml_config(&yaml).unwrap();
        let mut sim = simulation(&cfg, [0; 5], 0.0);
        sim.step(30);
        let state = sim.engine_state();
        assert!(state
            .particles
            .iter()
            .all(|p| p.force_pot.iter().all(|x| x.is_finite())
                && f32::from_bits(p.meta[3]).is_finite()));
        if beta == 0.0 {
            assert!(state
                .particles
                .iter()
                .all(|p| f32::from_bits(p.meta[3]) == 0.0));
        }
    }
}

#[test]
fn the_zero_coordination_limit_keeps_the_slope_for_power_one() {
    // The pair-specific range still covers the bond, but the global
    // coordination range is shorter. Neither endpoint counts the other.
    for (beta, n) in [(0.0, 1.0), (0.5, 1.0), (0.5, 1.5)] {
        let yaml = EXAMPLE
            .replace("count: 5", "count: 2")
            .replace("cutoffR: 2", "cutoffR: 0.75")
            .replace("cutoffD: 0.5", "cutoffD: 0.25")
            .replace(
                "beta: 0.65, n: 2",
                &format!("beta: {beta}, n: {n}, cutoffR: 2, cutoffD: 0.5"),
            );
        let cfg = parse_yaml_config(&yaml).unwrap();
        ensure_valid_config(&cfg).unwrap();
        let particles = (0..2)
            .map(|i| ParticleGpu {
                pos_radius: [3.0 + 1.25 * i as f32, 4.0, 4.0, 0.35],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                meta: [0, i, u32::MAX, 0],
                ..Default::default()
            })
            .collect();
        let sim =
            CpuSimulation::from_particles(&cfg, particles, vec![AuxParticleGpu::default(); 2], 7);
        let expected = if n == 1.0 {
            3.0 * beta * (-1.3_f32 * 1.25).exp()
        } else {
            0.0
        };
        let state = sim.engine_state();
        for (p, a) in state.particles.iter().zip(&state.aux) {
            assert_eq!(a.unwrapped_local[3], 0.0);
            assert!((f32::from_bits(p.meta[3]) - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn validation_and_round_trip_preserve_the_model_and_range() {
    let cfg = parse_yaml_config(&mixed()).unwrap();
    let yaml = serialize_yaml_config(&cfg).unwrap();
    assert!(yaml.contains("tersoff_conservative"));
    let copy = parse_yaml_config(&yaml).unwrap();
    assert!(copy.has_conservative_tersoff() && copy.requires_local_count());
    assert_eq!(copy.pairwise, cfg.pairwise);
    assert_eq!(copy.to_gpu_uniforms(0, 0).flags[2], 2);
    assert!(copy
        .to_gpu_pair_table()
        .iter()
        .all(|pair| pair.morse[3] >= 6.25));
    let npt=mixed().replace("integrator: velocityVerlet","integrator: langevin\n  barostat: cellRescale\n  targetPressure: 1\n  langevinGamma: 1\n  targetVelocity: 3");
    ensure_valid_config(&parse_yaml_config(&npt).unwrap()).unwrap();
    for bad in [
        mixed().replace(
            "tersoff_conservative:",
            "tersoff_simple:\n    B-B: { beta: 0.2 }\n  tersoff_conservative:",
        ),
        mixed() + "    B-A: { beta: 0.2 }\n",
        mixed().replace("n: 2 }", "n: 0.4 }"),
        mixed().replace("beta: 0.65", "beta: -0.1"),
        mixed().replace("beta: 0.65", "beta2: 1"),
        mixed().replace("cutoffR: 1.5", "cutoffR: 2.4"),
        mixed().replace("cutoffD: 0.5", "cutoffD: 0"),
        mixed().replace("width: 12", "width: 5"),
        mixed().replace("minGridSize: 2.5", "minGridSize: 2.49"),
    ] {
        let bad = parse_yaml_config(&bad).unwrap();
        assert!(ensure_valid_config(&bad).is_err(), "{bad:?}");
        assert!(bad.try_to_gpu_pair_table().is_err());
    }
}

#[test]
fn constant_energy_drift_and_checkpoint_continuation() {
    let cfg = parse_yaml_config(EXAMPLE).unwrap();
    let mut sim = simulation(&cfg, [0; 5], 0.0);
    let energy = |s: &CpuSimulation| {
        let stats = s.stats();
        f64::from(stats.sum_pe) + f64::from(stats.sum_ke)
    };
    let start = energy(&sim);
    let mut peak = 0.0f64;
    for _ in 0..100 {
        sim.step(10);
        peak = peak.max((energy(&sim) - start).abs());
    }
    assert!(peak < 1e-4, "max energy error {peak}");
    let saved = sim.engine_state();
    let stress = sim.pressure_tensor();
    sim.step(50);
    let mut resumed = CpuSimulation::new(&cfg, 7);
    resumed.restore_engine_state(&saved).unwrap();
    assert_eq!(resumed.pressure_tensor(), stress);
    resumed.step(50);
    assert!(resumed.engine_state().to_bytes() == sim.engine_state().to_bytes());
    assert_eq!(cfg.pairwise[0].kind, ForceKind::TersoffConservative);
}
