//! Models that ask much of the integer sums behind the neighbor list.

use hive_core::{CpuSimulation, ThermostatMode, ValidatedConfig};
use hive_gpu::GpuSimulation;

use crate::{config, constant_energy, engine, with_skin, LJ};

/// Neither small energies nor a force limit that is meant to be out of the way cost digits.
#[test]
fn forces_keep_their_digits_in_any_units() {
    let mut start = engine(&config(LJ, |_| ()));
    start.step(40);
    let frame = start.readback_snapshot().expect("frame");
    for (epsilon, max_force) in [(1.0, 1e12), (1e-3, 1e9), (1e-6, 1e5), (1e-10, 1e5)] {
        let text = LJ.replace("epsilon: 1.0", &format!("epsilon: {epsilon:?}"));
        let cfg = config(&text, |c| c.simulation.max_force = max_force);
        let found = |skin| {
            let cfg = ValidatedConfig::try_new(with_skin(&cfg, skin)).expect("valid");
            // The frame carries the forces of its own model until they are evaluated again.
            let mut sim = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
            sim.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
            let seen = sim.readback_snapshot().expect("frame");
            let mut all: Vec<_> = (0..seen.len())
                .map(|i| {
                    let [x, y, z] = seen.forces[i];
                    (seen.orig_ids[i], [x, y, z, seen.potential_energies[i]])
                })
                .collect();
            all.sort_by_key(|(id, _)| *id);
            all
        };
        let (cells, list) = (found(0.0), found(0.3));
        let largest = |k: usize| cells.iter().map(|(_, v)| v[k].abs()).fold(0.0, f32::max);
        let of_frame = frame.forces.iter().map(|f| f[0].abs()).fold(0.0, f32::max);
        let scale = largest(0) / (epsilon * of_frame);
        assert!((scale - 1.0).abs() < 1e-3, "{epsilon} {max_force}: {scale}");
        for k in 0..4 {
            let pairs = cells.iter().zip(&list);
            let error = pairs.map(|((_, a), (_, b))| (a[k] - b[k]).abs());
            let error = error.fold(0.0, f32::max) / largest(k);
            assert!(error < 5e-6, "{epsilon} {max_force}, column {k}: {error}");
        }
    }
}

/// The pressure tensor visits the pairs on its own and has to cap their forces like the list.
#[test]
fn the_pressure_tensor_caps_forces_like_the_list() {
    let mut start = engine(&config(LJ, |_| ()));
    start.step(40);
    let mut frame = start.readback_snapshot().expect("frame");
    frame.positions[0] = [3.0, 3.0, 3.0];
    frame.positions[1] = [3.1, 3.0, 3.0];
    // The weakest potential would vanish next to the kinetic part.
    frame.velocities.fill([0.0; 3]);
    for (epsilon, max_force) in [(1.0, 100.0), (1.0, 1e12), (1e-12, 1e5)] {
        let text = LJ.replace("epsilon: 1.0", &format!("epsilon: {epsilon:?}"));
        let cfg = with_skin(&config(&text, |c| c.simulation.max_force = max_force), 0.3);
        let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
        gpu.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
        let cpu = CpuSimulation::from_snapshot(&cfg, &frame, 5).expect("engine");
        let (found, expected) = (
            gpu.pressure_tensor().expect("tensor"),
            cpu.pressure_tensor(),
        );
        let ratio = found.0[0] / expected.0[0];
        assert!(
            (ratio - 1.0).abs() < 1e-4,
            "{epsilon} {max_force}: {found:?} {expected:?}"
        );
    }
}

/// The first rescaling divides by a kinetic energy that is tiny in absolute units.
#[test]
fn heating_from_rest_books_the_right_energy() {
    let first_steps = |skin: f32| {
        let cfg = config(LJ, |c| {
            constant_energy(c);
            let s = &mut c.simulation;
            s.thermostat = ThermostatMode::VelocityRescale;
            s.thermostat_tau = 0.1;
            s.initial_lattice = true;
            s.initial_core_scale = None;
            s.init_temperature = Some(0.0);
            s.neighbor_skin = skin;
        });
        let mut sim = engine(&cfg);
        let start = sim.conserved_energy().expect("read").expect("booked");
        sim.step(4);
        let end = sim.conserved_energy().expect("read").expect("booked");
        let frame = sim.readback_snapshot().expect("frame");
        let squares = frame.velocities.iter().flatten().map(|v| f64::from(v * v));
        (0.5 * squares.sum::<f64>(), end - start)
    };
    let (expected, drift) = first_steps(0.0);
    assert!(expected > 0.1 && drift.abs() < 0.05, "{expected} {drift}");
    let (listed, drift) = first_steps(0.2);
    assert!(drift.abs() < 0.05, "{drift}");
    let ratio = listed / expected;
    assert!((ratio - 1.0).abs() < 0.01, "{listed} {expected}");
}
