//! Compare adaptive reuse with a deliberately rebuilt list after every drift.
use hive_core::{
    parse_yaml_config, AuxParticleGpu, CpuSimulation, IntegratorMode, ParticleGpu, ThermostatMode,
};

const LJ: &str = include_str!("../../../tools/examples/lj-fluid.yml");

fn simulation(skin: f32, sites: &[([f32; 3], [f32; 3])], is_3d: bool) -> CpuSimulation {
    let mut cfg = parse_yaml_config(LJ).unwrap();
    let s = &mut cfg.simulation;
    s.count = sites.len() as u32;
    s.initial_lattice = false;
    s.integrator = IntegratorMode::VelocityVerlet;
    s.thermostat = ThermostatMode::None;
    s.neighbor_skin = skin;
    s.dt = 1. / 64.;
    s.three_dimensions = is_3d;
    s.size = [16., 16., 16.].into();
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (id, &([x, y, z], [vx, vy, vz])) in sites.iter().enumerate() {
        particles.push(ParticleGpu {
            pos_radius: [x, y, z, 0.5],
            vel_inv_mass: [vx, vy, vz, 1.],
            meta: [0, id as u32, u32::MAX, 0],
            ..Default::default()
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, y, z, 0.],
        });
    }
    CpuSimulation::from_particles(&cfg, particles, aux, 5)
}

fn compare(live: &mut CpuSimulation, fresh: &mut CpuSimulation, steps: u32) {
    for _ in 0..steps {
        live.step(1);
        fresh.step(1);
        assert_eq!(fresh.neighbor_list_builds(), Some(fresh.step_count() + 1));
        assert!(
            live.engine_state().to_bytes() == fresh.engine_state().to_bytes(),
            "trajectory changed at step {}",
            live.step_count()
        );
    }
}

#[test]
fn translating_a_periodic_row_does_not_invalidate_pair_distances() {
    // Equally spaced neighbors exert equal and opposite forces along the row.
    let row: Vec<_> = (0..8)
        .map(|i| ([2. * i as f32, 4., 6.], [8., -4., 0.]))
        .collect();
    for is_3d in [false, true] {
        let mut live = simulation(0.375, &row, is_3d);
        let mut fresh = simulation(1e-5, &row, is_3d);
        compare(&mut live, &mut fresh, 48);
        assert_eq!(live.neighbor_list_builds(), Some(1));
        assert!(live.stats().sum_pe < 0.);
    }
}

#[test]
fn one_fast_particle_can_use_more_than_half_the_skin() {
    // The enclosing box of the displacement vectors is wider than the skin
    // diagonally. No two particles together have consumed it yet.
    let sites = [
        ([1., 1., 1.], [8., 0., 0.]),
        ([3.9375, 1., 1.], [-3., 0., 0.]),
        ([8., 4., 1.], [0., 3., 0.]),
        ([8., 9., 1.], [0., -3., 0.]),
    ];
    let mut live = simulation(0.375, &sites, true);
    let mut fresh = simulation(1e-5, &sites, true);
    compare(&mut live, &mut fresh, 2);
    assert_eq!(live.neighbor_list_builds(), Some(1));
    compare(&mut live, &mut fresh, 1);
    assert_eq!(live.neighbor_list_builds(), Some(2));
    assert!(live.snapshot().forces[0][0] > 0.);
}

#[test]
fn two_equally_fast_particles_enter_range_across_a_periodic_face() {
    let sites = [
        ([1.5, 1., 1.], [-8., 0., 0.]),
        ([14.5625, 1., 1.], [8., 0., 0.]),
    ];
    let mut live = simulation(0.375, &sites, false);
    let mut fresh = simulation(1e-5, &sites, false);
    compare(&mut live, &mut fresh, 1);
    assert_eq!(live.neighbor_list_builds(), Some(1));
    compare(&mut live, &mut fresh, 1);
    assert_eq!(live.neighbor_list_builds(), Some(2));
    assert!(live.snapshot().forces[0][0] < 0.);
}
