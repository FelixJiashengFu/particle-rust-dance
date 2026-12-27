//! Forces, energies and virials against the CPU engine and the cell search.

use hive_core::{BoundaryMode, CpuSimulation, ParticleGpu, SimulationConfig};
use hive_gpu::GpuSimulation;

use super::{builds, config, constant_energy, engine, state, with_skin, FIELDS, LJ, MIXTURE, NPT};

fn systems() -> Vec<(&'static str, SimulationConfig)> {
    let flat = |c: &mut SimulationConfig| {
        let s = &mut c.simulation;
        s.three_dimensions = false;
        s.size = [40.0, 38.0, 1.0].into();
    };
    vec![
        ("fluid", config(LJ, |_| {})),
        ("constant pressure", config(NPT, |_| {})),
        ("mixture", config(MIXTURE, |_| {})),
        ("flat mixture", config(MIXTURE, flat)),
        (
            "compensated mixture",
            config(MIXTURE, |c| c.simulation.compensated_drift = true),
        ),
        (
            "soft walls",
            config(MIXTURE, |c| c.simulation.boundary = BoundaryMode::SoftWall),
        ),
        ("fields", config(&format!("{MIXTURE}{FIELDS}"), |_| {})),
    ]
}

fn by_id(mut particles: Vec<ParticleGpu>) -> Vec<ParticleGpu> {
    particles.sort_by_key(ParticleGpu::orig_id);
    particles
}

/// Evaluates the forces of one frame with the list, with the cells and on the CPU.
pub fn expect_the_same_forces(name: &str, cfg: &SimulationConfig) {
    let mut cells = engine(cfg);
    // Move away from a perfect lattice, whose forces vanish.
    cells.step(40);
    let frame = cells.readback_snapshot().expect("frame");
    let listed_cfg = with_skin(cfg, 0.4);
    let gpu = |cfg| {
        let mut sim = GpuSimulation::new_headless_from_snapshot(cfg, &frame).expect("engine");
        sim.restart_from_snapshot(cfg, &frame, 5).expect("restart");
        (sim.engine_state().expect("state"), sim.readback_stats())
    };
    let (listed, listed_stats) = gpu(&listed_cfg);
    let (cells, cell_stats) = gpu(cfg);
    let cpu = CpuSimulation::from_snapshot(&listed_cfg, &frame, 5).expect("engine");
    assert!(cpu.neighbor_list_builds().is_some());

    let listed = by_id(listed.particles);
    let scale = listed
        .iter()
        .flat_map(|p| p.force_pot)
        .fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(scale > 1.0, "{name}: {scale}");
    let references = [
        ("cells", by_id(cells.particles), cell_stats.expect("stats")),
        ("CPU", by_id(cpu.engine_state().particles), cpu.stats()),
    ];
    let stats = listed_stats.expect("stats");
    for (which, particles, totals) in references {
        for (a, b) in listed.iter().zip(&particles) {
            assert_eq!(a.pos_radius, b.pos_radius, "{name}, {which}");
            for (x, y) in a.force_pot.iter().zip(b.force_pot) {
                assert!(
                    (x - y).abs() < 5e-6 * scale,
                    "{name}, {which}: {x} and {y} of {scale}"
                );
            }
        }
        for (x, y) in [
            (stats.sum_ke, totals.sum_ke),
            (stats.sum_pe, totals.sum_pe),
            (stats.sum_virial, totals.sum_virial),
        ] {
            let scale = y.abs().max(scale).max(100.0);
            assert!((x - y).abs() < 2e-5 * scale, "{name}, {which}: {x} and {y}");
        }
    }
}

#[test]
fn forces_energies_and_virials_agree_with_both_searches() {
    for (name, cfg) in systems() {
        expect_the_same_forces(name, &cfg);
    }
}

/// Rows of this length are added up in pieces.
#[test]
fn rows_of_many_hundred_neighbors_lose_nothing() {
    let soft = r#"
simulation:
  count: 1728
  initialLattice: true
  threeDimensions: true
  size: { width: 12, height: 12, depth: 12 }
  boundary: periodic
  integrator: langevin
  targetVelocity: 3.0
  minGridSize: 5.4
  neighborSkin: 0.4
particles: { A: { mass: 1.0 } }
interactions:
  gaussian: { A-A: { A: 3.0, sigma: 2.5, r0: 0.0, switchOn: 4.0, switchOff: 5.4 } }
"#;
    let cfg = config(soft, |_| {});
    let mut gpu = engine(&cfg);
    gpu.step(30);
    let info = gpu.neighbor_list().expect("counters").expect("list");
    assert!(info.longest_row > 700, "{info:?}");
    let frame = gpu.readback_snapshot().expect("frame");
    let cpu = CpuSimulation::from_snapshot(&cfg, &frame, 5).expect("engine");
    let expected = by_id(cpu.engine_state().particles);
    let forces = frame.forces.iter().zip(&frame.potential_energies);
    for ((f, e), p) in forces.zip(&expected) {
        for (x, y) in f.iter().chain([e]).zip(p.force_pot) {
            assert!((x - y).abs() < 2e-3, "{x} and {y}");
        }
    }
    // The same forces come from the cells when the row has no room.
    let mut short = engine(&cfg);
    short.set_neighbor_row_capacity(Some(600)).expect("rows");
    short.step(30);
    assert!(state(&short) == state(&gpu));
}

/// The worst case for the integer sums: equal terms with a large remainder, thousands of them.
#[test]
fn thousands_of_equal_terms_do_not_overflow() {
    let crowd = r#"
simulation:
  count: 3001
  threeDimensions: true
  size: { width: 12, height: 12, depth: 12 }
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  minGridSize: 3.0
  neighborSkin: 0.4
particles: { A: { mass: 1.0 } }
interactions:
  harmonic: { A-A: { k: 1.0, r0: 0.0, cutoff: 3.0 } }
"#;
    let cfg = config(crowd, |_| {});
    let mut frame = engine(&cfg).readback_snapshot().expect("frame");
    for eighth in 1..8 {
        // One particle feels all others, which sit in one point and do not feel each other. One
        // unit of force is 1/32.
        let distance = 1.0 + eighth as f32 / 256.0;
        frame.positions.fill([5.0; 3]);
        frame.positions[0][0] += distance;
        for capacity in [Some(3007), Some(7)] {
            let mut sim = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
            sim.set_neighbor_row_capacity(capacity).expect("rows");
            sim.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
            let forces = sim.readback_snapshot().expect("frame").forces;
            let expected = -3000.0 * (frame.positions[0][0] - 5.0);
            let error = (forces[0][0] - expected).abs();
            assert!(error < 1e-2, "{distance}: {} {expected}", forces[0][0]);
        }
    }
}

/// Many partners that push the same way at the cap must not turn the sum around.
#[test]
fn a_crowd_at_the_force_cap_keeps_its_direction() {
    let crowd = r#"
simulation:
  count: 1301
  threeDimensions: true
  size: { width: 30, height: 30, depth: 30 }
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  maxForce: 500
  minGridSize: 2.5
  neighborSkin: 0.3
particles: { A: { mass: 1.0 } }
interactions:
  harmonic: { A-A: { k: 1000, r0: 2.5, cutoff: 2.5 } }
"#;
    for members in [600usize, 900, 1300] {
        let cfg = config(crowd, |c| c.simulation.count = members as u32 + 1);
        let mut frame = engine(&cfg).readback_snapshot().expect("frame");
        for (i, position) in frame.positions.iter_mut().enumerate() {
            let (angle, r) = (i as f32 * 2.4, 0.05 * (i as f32 / members as f32).sqrt());
            let along = 10.0 + 1e-4 * i as f32;
            *position = [along, 10.0 + r * angle.cos(), 10.0 + r * angle.sin()];
        }
        frame.positions[members] = [11.0, 10.0, 10.0];
        for capacity in [1400, 7] {
            let mut sim = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
            sim.set_neighbor_row_capacity(Some(capacity)).expect("rows");
            sim.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
            let seen = sim.readback_snapshot().expect("frame");
            let probe = seen.orig_ids.iter().position(|&id| id == members as u32);
            let force = seen.forces[probe.expect("probe")];
            assert!(force[0] > 499.0, "{members} members, {capacity}: {force:?}");
        }
    }
}

#[test]
fn a_short_trajectory_follows_the_cpu() {
    for (name, cfg) in systems() {
        let cfg = with_skin(&cfg, 0.4);
        let mut gpu = engine(&cfg);
        let mut cpu = CpuSimulation::try_new(&cfg, 5).expect("engine");
        gpu.step(60);
        cpu.step(60);
        let (a, b) = (gpu.readback_snapshot().expect("frame"), cpu.snapshot());
        assert_eq!(a.orig_ids, b.orig_ids);
        for (p, q) in a.positions.iter().zip(&b.positions) {
            let d = a.min_image_delta(*p, *q);
            assert!(d.iter().all(|x| x.abs() < 2e-3), "{name}: {p:?} {q:?}");
        }
        // Both engines apply the same criterion to nearly the same positions.
        let cpu_builds = cpu.neighbor_list_builds().expect("list");
        let difference = builds(&gpu).abs_diff(cpu_builds);
        assert!(difference <= 2, "{name}: {} {cpu_builds}", builds(&gpu));
    }
}

/// The forces of every pair cancel to the last bit, so the momentum changes only by the rounding
/// of the velocities, and the energy is as steady as with the cell search.
#[test]
fn momentum_and_energy_are_conserved_over_a_long_run() {
    let cfg = with_skin(&config(LJ, constant_energy), 0.4);
    let measure = |sim: &mut GpuSimulation| {
        let (frame, stats) = sim.readback_snapshot_with_stats().expect("frame");
        let momentum = frame.velocities.iter().fold([0.0f64; 3], |sum, v| {
            std::array::from_fn(|k| sum[k] + f64::from(v[k]))
        });
        let energy = f64::from(stats.sum_ke) + f64::from(stats.sum_pe);
        (momentum, energy / frame.len() as f64)
    };
    let mut sim = engine(&cfg);
    let (p0, e0) = measure(&mut sim);
    sim.step(5000);
    let (p1, e1) = measure(&mut sim);
    let n = f64::from(sim.particle_count());
    for k in 0..3 {
        assert!((p1[k] - p0[k]).abs() < 1e-6 * n, "{p0:?} {p1:?}");
    }
    assert!((e1 - e0).abs() < 2e-3, "{e0} {e1}");
}
