use hive_core::force_check::{check, Outcome, Report, Settings, TrajectoryMonitor};
use hive_core::{
    ensure_valid_config, parse_yaml_config, AuxParticleGpu, CpuSimulation, ParticleGpu,
};

fn simulation(interactions: &str, three: bool, positions: &[[f32; 3]]) -> CpuSimulation {
    let text = format!(
        "simulation:
  count: {}
  threeDimensions: {three}
  boundary: periodic
  size: {{ width: 12, height: 12, depth: 12 }}
  minGridSize: 2.5
  cutoffR: 2
  cutoffD: 0.5
  maxForce: 100000
particles:
  A: {{ mass: 2, radius: 0.4, distribution: 1 }}
interactions:
{interactions}",
        positions.len()
    );
    let cfg = parse_yaml_config(&text).unwrap();
    ensure_valid_config(&cfg).unwrap();
    let particles = positions
        .iter()
        .enumerate()
        .map(|(i, &[x, y, z])| ParticleGpu {
            pos_radius: [x, y, if three { z } else { 0.0 }, 0.4],
            vel_inv_mass: [0.25, -0.125, if three { 0.375 } else { 0.0 }, 0.5],
            meta: [0, 100 - i as u32, u32::MAX, 0],
            ..Default::default()
        })
        .collect();
    let aux = vec![AuxParticleGpu::default(); positions.len()];
    CpuSimulation::from_particles(&cfg, particles, aux, 42)
}

fn audit(sim: &CpuSimulation) -> Report {
    check(
        sim.config(),
        &sim.snapshot(),
        &sim.stats(),
        Some(sim.pressure_tensor()),
        Settings::default(),
    )
    .unwrap()
}

const POINTS: [[f32; 3]; 5] = [
    [11.5, 4.0, 4.0],
    [0.85, 4.3, 4.0],
    [1.5, 6.0, 4.1],
    [2.5, 4.0, 5.1],
    [11.6, 6.03, 4.17],
];

#[test]
fn monitor_records_transients_even_when_the_last_frame_is_quiet() {
    let sim = simulation(
        "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        true,
        &POINTS,
    );
    let cfg = sim.config();
    let mut frame = sim.snapshot();
    frame.step = 31;
    frame.velocities.fill([0.0; 3]);
    frame.forces.fill([0.0; 3]);
    frame.potential_energies.fill(0.0);
    frame.potential_energies[0] = 1.0e8;
    let mut monitor = TrajectoryMonitor::new(cfg, &frame, None).unwrap();
    assert!(monitor.observe(cfg, &frame, None).is_err());
    let mut spike = frame.clone();
    spike.step = 34;
    spike.velocities[1] = [0.25, 0.0, 0.0];
    spike.forces[2][1] = cfg.simulation.max_force;
    monitor.observe(cfg, &spike, None).unwrap();
    frame.step = 36;
    monitor.observe(cfg, &frame, None).unwrap();
    assert_eq!(monitor.samples, 3);
    assert_eq!(monitor.max_energy_change_per_particle, 0.0625 / 5.0);
    assert_eq!(monitor.max_energy_change_step, 34);
    assert_eq!(monitor.max_momentum_change_per_particle, 0.5 / 5.0);
    assert_eq!(monitor.max_momentum_change_step, 34);
    assert_eq!(monitor.near_cap_frames, 1);
    assert_eq!(monitor.first_near_cap_step, Some(34));
    assert_eq!(monitor.peak_near_force_cap, 1);
    assert_eq!(monitor.last.near_force_cap, 0);
    assert_eq!(monitor.last.energy, monitor.initial.energy);
    frame.step += 1;
    frame.velocities[1][2] = f32::NAN;
    assert!(monitor.observe(cfg, &frame, None).is_err());
    frame.velocities.clear();
    assert!(monitor.observe(cfg, &frame, None).is_err());
    assert_eq!(monitor.samples, 3);
}

#[test]
fn reference_checks_radial_angular_and_environment_terms_and_all_tensor_components() {
    for rule in [
        "  morse:\n    A-A: { De: 1, a: 2, re: 1, switchOn: 1.5, switchOff: 2.5 }",
        "  gaussian:\n    A-A: { A: 4, r0: 2.2, sigma: 0.5, switchOn: 1.5, switchOff: 2.5 }",
        "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        "  mie:\n    A-A: { n: 8, m: 4, sigma: 1.2, epsilon: 1, switchOn: 1.5, switchOff: 2.5 }",
        "  buckingham:\n    A-A: { A: 150, B: 2, C: 2, r_min: 0.5, switchOn: 1.5, switchOff: 2.5 }",
        "  lennardJones:\n    A-A: { sigma: 1.2, epsilon: 1.5, shiftedForceCutoff: 2.5 }",
        "  yukawa:\n    A-A: { strength: 1.5, kappa: 0.7, cutoff: 2.5 }\n  wca:\n    A-A: { sigma: 1.4, epsilon: 0.3 }",
        "  stillinger_weber:\n    A-A-A: { epsilon: 1, sigma: 1.2, a: 1.9, lambda: 21, gamma: 1.2, A: 7.05, B: 0.60, p: 4, q: 0 }",
        "  tersoff_conservative:\n    A-A: { A: 40, B: 12, lambda1: 2.8, lambda2: 1.3, beta: 0.65, n: 2 }",
        "  suttonChen:\n    A-A: { epsilon: 0.05, a: 1.9, n: 9, m: 6, c: 39.432, switchOn: 1.5, switchOff: 2.5 }\n  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        "  gravity:\n    A: { force: -1.5 }\n  harmonicTrap:\n    A: { k: 0.5 }",
    ] {
        for three in [true, false] {
            let sim = simulation(rule, three, &POINTS);
            let report = audit(&sim);
            assert_eq!(report.outcome, Outcome::Pass, "{rule} 3D={three}: {report:#?}");
            assert_eq!(report.atoms[0].id, 96);
            assert_eq!(report.bulk.unwrap().pressure.len(), if three {6} else {3});
        }
    }
}

#[test]
fn legacy_coordination_and_missing_long_range_neighbors_are_detected() {
    let legacy = simulation("  tersoff_simple:\n    A-A: { A: 40, B: 12, lambda1: 2.8, lambda2: 1.3, beta: 0.65, n: 2 }", true, &POINTS);
    let report = audit(&legacy);
    assert_eq!(report.outcome, Outcome::Mismatch);
    assert!(report.max_force_error > 0.5);
    assert!(report.notes.iter().any(|s| s.contains("tersoff_simple")));
    let missing = simulation(
        "  harmonic:\n    A-A: { k: 2, r0: 1 }",
        true,
        &[[1., 1., 1.], [6.5, 1., 1.]],
    );
    let report = audit(&missing);
    assert_eq!(report.outcome, Outcome::Mismatch);
    assert!((report.max_force_error - 9.0).abs() < 1e-6);
    assert!(report.notes.iter().any(|s| s.contains("unbounded")));
}

#[test]
fn the_reference_uses_the_same_summation_order_after_rebinning() {
    let sim = simulation(
        "  tersoff_conservative:\n    A-A: { A: 40, B: 12, lambda1: 2.8, lambda2: 1.3, beta: 0.65, n: 2 }",
        true,
        &POINTS,
    );
    let original = sim.snapshot();
    let shuffled = original.filter_by_indices(&[2, 3, 0, 4, 1]);
    let evaluate = |frame| {
        let report = check(
            sim.config(),
            frame,
            &sim.stats(),
            Some(sim.pressure_tensor()),
            Settings::default(),
        )
        .unwrap();
        let mut values = report
            .atoms
            .iter()
            .flat_map(|a| a.force.iter().map(|c| c.reference))
            .collect::<Vec<_>>();
        let bulk = report.bulk.unwrap();
        values.extend([bulk.energy.reference, bulk.virial.reference]);
        values.extend(bulk.pressure.iter().map(|c| c.reference));
        values
    };
    assert_eq!(evaluate(&original), evaluate(&shuffled));
}

#[test]
fn a_bond_outside_a_cutoff_can_move_inside_on_a_difference_probe() {
    let sim = simulation(
        "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        true,
        &[[1., 1., 1.], [3.500_02, 1., 1.]],
    );
    let report = audit(&sim);
    // Neither atom feels the force at the center. Both the coordinate
    // displacement and xx compression can cross the hard cutoff.
    let force = &report.atoms[0].force[0];
    assert_eq!(force.engine, 0.0);
    assert_eq!(force.outcome, Outcome::Inconclusive);
    assert!(force.uncertainty > 1.0);
    let bulk = report.bulk.unwrap();
    assert_eq!(bulk.virial.outcome, Outcome::Inconclusive);
    assert_eq!(bulk.pressure[0].outcome, Outcome::Inconclusive);
}

#[test]
fn bounded_terms_do_not_hide_an_unbounded_partner_from_the_reference() {
    let sim = simulation(
        "  morse:\n    A-A: { De: 1, a: 2, re: 1, switchOn: 1.5, switchOff: 2.5 }\n  harmonic:\n    A-A: { k: 2, r0: 1 }",
        true,
        &[[1., 1., 1.], [6.5, 1., 1.]],
    );
    let report = audit(&sim);
    assert_eq!(report.outcome, Outcome::Mismatch);
    assert!((report.max_force_error - 9.0).abs() < 1e-6);
}

#[test]
fn discontinuity_no_signal_and_bad_inputs_cannot_receive_a_pass() {
    let rule = "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }";
    for distance in [1.0, 2.5] {
        let sim = simulation(rule, true, &[[1., 1., 1.], [1.0 + distance, 1., 1.]]);
        assert_eq!(audit(&sim).outcome, Outcome::Inconclusive);
    }
    let sim = simulation(rule, true, &POINTS);
    let mut frame = sim.snapshot();
    for settings in [
        Settings {
            ids: vec![98, 98],
            ..Default::default()
        },
        Settings {
            ids: vec![123],
            ..Default::default()
        },
        Settings {
            displacement: f64::NAN,
            ..Default::default()
        },
        Settings {
            relative: -0.1,
            ..Default::default()
        },
    ] {
        assert!(check(sim.config(), &frame, &sim.stats(), None, settings).is_err());
    }
    frame.forces[0][0] = f32::NAN;
    assert!(check(
        sim.config(),
        &frame,
        &sim.stats(),
        None,
        Settings::default()
    )
    .is_err());
}

#[test]
fn report_counts_near_limit_particles_across_the_entire_frame() {
    let sim = simulation(
        "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        true,
        &POINTS,
    );
    let mut frame = sim.snapshot();
    frame.forces[2] = [0.0, sim.config().simulation.max_force, 0.0];
    frame.velocities[1] = [-sim.config().simulation.max_velocity, 0.0, 0.0];
    let settings = Settings {
        sample: 1,
        ..Default::default()
    };
    let result = check(sim.config(), &frame, &sim.stats(), None, settings).unwrap();
    assert_eq!((result.near_force_cap, result.near_velocity_cap), (1, 1));
}

#[test]
fn diagnostics_use_the_supplied_forces_and_deterministic_particle_ids() {
    let sim = simulation(
        "  harmonic:\n    A-A: { k: 2, r0: 1, cutoff: 2.5 }",
        true,
        &POINTS,
    );
    let mut frame = sim.snapshot();
    let index = frame.orig_ids.iter().position(|&id| id == 99).unwrap();
    frame.forces[index][1] += 0.2;
    let settings = Settings {
        ids: vec![99],
        ..Default::default()
    };
    let report = check(sim.config(), &frame, &sim.stats(), None, settings).unwrap();
    assert_eq!(report.atoms.len(), 1);
    assert_eq!(report.outcome, Outcome::Mismatch);
    assert_eq!(report.atoms[0].force[1].outcome, Outcome::Mismatch);
    assert!((report.max_force_error - 0.2).abs() < 1e-5);
}

/// A neighbor list caps the force of one potential below a `maxForce` far beyond ordinary forces.
#[test]
fn overlapping_particles_are_near_the_force_limit_with_and_without_a_neighbor_list() {
    for (skin, limit) in [(0.0, 1e5), (0.8, 262_144.0 * 24.0 * 0.0104 / 3.4)] {
        let text = format!(
            "simulation:
  count: 2
  threeDimensions: true
  boundary: periodic
  size: {{ width: 18, height: 18, depth: 18 }}
  minGridSize: 8.5
  neighborSkin: {skin}
  maxForce: 100000
particles:
  Ar: {{ mass: 0.004141, radius: 1.7, distribution: 1 }}
interactions:
  lennardJones:
    Ar-Ar: {{ sigma: 3.4, epsilon: 0.0104, shiftedForceCutoff: 8.5 }}"
        );
        let cfg = parse_yaml_config(&text).unwrap();
        ensure_valid_config(&cfg).unwrap();
        let particle = |id: u32, x: f32| ParticleGpu {
            pos_radius: [x, 3.0, 3.0, 1.7],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / 0.004141],
            meta: [0, id, u32::MAX, 0],
            ..Default::default()
        };
        let particles = vec![particle(0, 3.0), particle(1, 3.2)];
        let sim = CpuSimulation::from_particles(&cfg, particles, vec![Default::default(); 2], 42);
        let frame = sim.snapshot();
        let force = f64::from(frame.forces[0][0].abs());
        assert!((force / limit - 1.0).abs() < 1e-5, "{skin}: {force}");
        let monitor = TrajectoryMonitor::new(sim.config(), &frame, None).unwrap();
        assert_eq!(monitor.peak_near_force_cap, 2, "{skin}");
    }
}
