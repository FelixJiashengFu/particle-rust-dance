use glam::DVec3;
use hive_core::force_check::{check, Outcome, Report, Settings};
use hive_core::CpuSimulation;

use crate::common::{
    cluster_energy, config, crystal, free_cluster, noise, place, Metal, AG, AU, CU, NI,
};

const RANGE: [f64; 2] = [1.6, 2.1];

/// Atoms on a jittered grid, near enough to feel strong repulsion and far enough to stay below the
/// force cap.
fn random_cluster(count: usize, seed: usize) -> Vec<DVec3> {
    (0..count)
        .map(|i| {
            let grid = DVec3::new((i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64);
            let jitter = DVec3::from_array([0, 1, 2].map(|k| noise(seed + 3 * i + k)));
            DVec3::splat(8.0) + 0.72 * grid + 0.11 * jitter
        })
        .collect()
}

fn by_id(sim: &CpuSimulation) -> Vec<DVec3> {
    let snap = sim.snapshot();
    let mut forces = vec![DVec3::ZERO; snap.forces.len()];
    for (id, f) in snap.orig_ids.iter().zip(&snap.forces) {
        forces[*id as usize] = DVec3::from_array(f.map(f64::from));
    }
    forces
}

/// Central difference of the reference energy along one direction for every atom.
fn slope(x: &[DVec3], direction: &[DVec3], energy: impl Fn(&[DVec3]) -> f64) -> f64 {
    let h = 1e-5;
    let at = |h: f64| {
        let moved: Vec<_> = x.iter().zip(direction).map(|(p, d)| *p + h * *d).collect();
        energy(&moved)
    };
    (at(-h) - at(h)) / (2.0 * h)
}

#[test]
fn forces_and_stress_on_random_clusters_are_derivatives_of_the_energy() {
    let copper_nickel = [
        CU.reduced(),
        Metal {
            epsilon: 1.27,
            a: 0.975,
            ..NI
        },
    ];
    let silver_gold = [
        AG.reduced(),
        Metal {
            epsilon: 5.03,
            a: 0.998,
            ..AU
        },
    ];
    for (case, metals) in [copper_nickel, silver_gold].into_iter().enumerate() {
        for (seed, only_first) in [(1, true), (100, false), (900, false)] {
            let x = random_cluster(17, seed + case);
            let kinds: Vec<usize> = (0..x.len())
                .map(|i| usize::from(!only_first && noise(7 * i + seed) > 0.0))
                .collect();
            let sim = free_cluster(&metals, &x, &kinds, RANGE);
            // The engine sees positions rounded to single precision.
            let x: Vec<_> = x.iter().map(|p| p.as_vec3().as_dvec3()).collect();
            let energy = |x: &[DVec3]| cluster_energy(x, &kinds, &metals, RANGE);
            let forces = by_id(&sim);
            let scale = forces.iter().map(|f| f.length()).fold(1.0, f64::max);
            for i in 0..x.len() {
                for axis in DVec3::AXES {
                    let mut direction = vec![DVec3::ZERO; x.len()];
                    direction[i] = axis;
                    let exact = slope(&x, &direction, energy);
                    let error = (exact - forces[i].dot(axis)).abs();
                    assert!(error < 3e-6 * scale, "atom {i}: {error} of {scale}");
                }
            }
            let net: DVec3 = forces.iter().sum();
            let torque: DVec3 = x
                .iter()
                .zip(&forces)
                .map(|(p, f)| (*p - x[0]).cross(*f))
                .sum();
            assert!(net.length() < 2e-6 * scale, "net force {net} of {scale}");
            assert!(torque.length() < 4e-6 * scale, "torque {torque} of {scale}");

            let stats = sim.stats();
            let potential = energy(&x);
            assert!((f64::from(stats.sum_pe) / potential - 1.0).abs() < 1e-6);
            let virial = slope(&x, &x, energy);
            assert!((f64::from(stats.sum_virial) - virial).abs() < 5e-6 * scale * 8.0);
            let stress = sim.pressure_tensor().0;
            for (k, (a, b)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                .into_iter()
                .enumerate()
            {
                let strain: Vec<_> = x.iter().map(|p| DVec3::AXES[a] * p[b]).collect();
                let error = (slope(&x, &strain, energy) - stress[k] * 8000.0).abs();
                assert!(error < 4e-5 * scale, "tensor {k}: {error} of {scale}");
            }
        }
    }
}

fn audit(sim: &CpuSimulation) -> Report {
    let settings = Settings {
        sample: 4,
        ..Settings::default()
    };
    let stress = sim.pressure_tensor();
    check(
        sim.config(),
        &sim.snapshot(),
        &sim.stats(),
        Some(stress),
        settings,
    )
    .unwrap()
}

/// A crystal in eV and Angstrom with a strain on every axis and displaced atoms.
fn strained(metal: &Metal) -> CpuSimulation {
    let mut cfg = crystal(metal, 4, 1.01, [1.6, 1.9]);
    let size = &mut cfg.simulation.size;
    size.width *= 1.03;
    size.depth *= 0.98;
    cfg.simulation.dt = 0.05;
    let mut sim = CpuSimulation::new(&cfg, 3);
    let snap = sim.snapshot();
    let x: Vec<_> = snap
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let jitter = DVec3::from_array([0, 1, 2].map(|k| noise(3 * i + k)));
            DVec3::from_array(p.map(f64::from)) + 0.12 * jitter
        })
        .collect();
    sim = place(&cfg, &x, &vec![0; x.len()]);
    sim.step(2);
    sim
}

#[test]
fn the_force_check_confirms_strained_crystals_with_its_own_energy() {
    for metal in [CU, AG, AU] {
        let report = audit(&strained(&metal));
        assert_eq!(report.outcome, Outcome::Pass, "{}: {report:#?}", metal.name);
        let bulk = report.bulk.unwrap();
        // The energies agree far within the general tolerance of the check.
        let relative = bulk.energy.absolute_error / bulk.energy.reference.abs();
        assert!(relative < 1e-6, "{}: {relative}", metal.name);
    }
}

#[test]
fn the_force_check_notices_a_wrong_embedding_strength() {
    let sim = strained(&CU);
    let mut wrong = sim.config().clone();
    let c = wrong.pairwise[0].params.get_mut("c").unwrap();
    *c *= 1.01;
    let snap = sim.snapshot();
    let report = check(&wrong, &snap, &sim.stats(), None, Settings::default()).unwrap();
    assert_eq!(report.outcome, Outcome::Mismatch);
}

/// Other potentials between the same atoms keep their own terms.
#[test]
fn metals_combine_with_radial_and_angular_terms() {
    let yaml = "simulation:
  count: 40
  threeDimensions: true
  boundary: periodic
  size: { width: 6, height: 6, depth: 6 }
  minGridSize: 2.4
particles:
  M: { mass: 1, radius: 0.35 }
  S: { mass: 1, radius: 0.35 }
interactions:
  suttonChen:
    M-M: { epsilon: 0.02, a: 1.4, n: 9, m: 6, c: 39.432, switchOn: 1.8, switchOff: 2.4 }
  morse:
    M-M: { De: 0.3, a: 2, re: 1.2, switchOn: 1.8, switchOff: 2.4 }
  lennardJones:
    M-S: { sigma: 1, epsilon: 1, shiftedForceCutoff: 2.2 }
  stillinger_weber:
    S-S-S: { epsilon: 1, sigma: 1.2, a: 1.9, lambda: 21, gamma: 1.2, A: 7.05, B: 0.60, p: 4, q: 0 }
";
    let cfg = config(yaml);
    let x: Vec<_> = (0..40)
        .map(|i| {
            let grid = DVec3::new((i % 4) as f64, (i / 4 % 4) as f64, (i / 16) as f64);
            let jitter = DVec3::from_array([0, 1, 2].map(|k| noise(3 * i + k)));
            DVec3::splat(0.4) + 1.35 * grid + 0.15 * jitter
        })
        .collect();
    let kinds: Vec<usize> = (0..40).map(|i| usize::from(i % 3 == 0)).collect();
    let report = audit(&place(&cfg, &x, &kinds));
    assert_eq!(report.outcome, Outcome::Pass, "{report:#?}");
}

#[test]
fn an_atom_without_neighbors_has_no_energy_and_no_force() {
    let x = [DVec3::splat(4.0), DVec3::new(4.0, 4.0, 12.0)];
    let sim = free_cluster(&[CU.reduced()], &x, &[0, 0], RANGE);
    let snap = sim.snapshot();
    assert_eq!(snap.potential_energies, [0.0, 0.0]);
    assert_eq!(snap.forces, [[0.0; 3]; 2]);
    // At the edge of the window the density vanishes like t^3 and its root like t^(3/2). The force
    // on the last bond is therefore continuous, but it grows as fast as the square root of t.
    let bond = |gap: f64| {
        let x = [
            DVec3::splat(4.0),
            DVec3::new(4.0, 4.0, 4.0 + RANGE[1] - gap),
        ];
        by_id(&free_cluster(&[CU.reduced()], &x, &[0, 0], RANGE))[1]
            .z
            .abs()
    };
    let ratio = bond(1e-3) / bond(1e-2);
    assert!((ratio - 0.1f64.sqrt()).abs() < 0.01, "{ratio}");
}
