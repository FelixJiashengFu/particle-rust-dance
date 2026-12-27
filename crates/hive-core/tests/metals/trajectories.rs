use hive_core::{
    BarostatMode, ConversionDef, CpuSimulation, IntegratorMode, SimulationConfig, SpeciesSpec,
    ThermostatMode,
};

use crate::common::{config, crystal, CU, NI};

const WINDOW: [f64; 2] = [1.6, 1.9];

/// 256 atoms at `temperature`, in units of the energy, with the mass of the atom as unit.
fn hot(temperature: f32) -> SimulationConfig {
    let mut cfg = crystal(&CU.reduced(), 4, 1.0, WINDOW);
    cfg.simulation.init_temperature = Some(temperature);
    cfg.simulation.dt = 5e-4;
    cfg
}

/// Copper and nickel share one lattice at random. The lengths differ by 2.5 percent.
fn alloy() -> SimulationConfig {
    let mut cfg = hot(6.0);
    let (nickel, epsilon) = (NI.reduced(), NI.epsilon / CU.epsilon);
    let [mut like, mut unlike] = [cfg.pairwise[0].clone(), cfg.pairwise[0].clone()];
    like.pair = ["Ni".into(), "Ni".into()];
    like.params.insert("epsilon".into(), epsilon as f32);
    like.params.insert("a".into(), (NI.a / CU.a) as f32);
    assert_eq!(like.params["n"], nickel.n as f32);
    unlike.pair = ["Cu".into(), "Ni".into()];
    unlike.params.clear();
    cfg.pairwise.extend([like, unlike]);
    let mut species: SpeciesSpec = cfg.particles[0].clone();
    species.name = "Ni".into();
    species.def.mass = 58.693 / 63.546;
    cfg.particles.push(species);
    config(&hive_core::serialize_yaml_config(&cfg).unwrap())
}

fn total_energy(sim: &CpuSimulation) -> f64 {
    let stats = sim.stats();
    f64::from(stats.sum_pe) + f64::from(stats.sum_ke)
}

#[test]
fn energy_and_momentum_are_conserved_in_a_hot_alloy() {
    let drift = |dt: f32| {
        let mut cfg = alloy();
        cfg.simulation.dt = dt;
        cfg.simulation.neighbor_skin = 0.1;
        let mut sim = CpuSimulation::new(&cfg, 4);
        let steps = (0.06 / dt).round() as u32;
        let start = total_energy(&sim);
        let mut peak = 0.0f64;
        for _ in 0..steps / 5 {
            sim.step(5);
            peak = peak.max((total_energy(&sim) - start).abs());
        }
        let state = sim.engine_state();
        let mut momentum = [0.0f64; 3];
        for p in &state.particles {
            for (sum, v) in momentum.iter_mut().zip(p.vel_inv_mass) {
                *sum += f64::from(v) / f64::from(p.vel_inv_mass[3]);
            }
        }
        assert!(momentum.iter().all(|p| p.abs() < 1e-3), "{momentum:?}");
        // The atoms exchange energy with the lattice by far more than the error.
        assert!(state.stats.sum_ke < 0.75 * 256.0 * 1.5 * 6.0);
        peak
    };
    let (coarse, fine) = (drift(1e-3), drift(5e-4));
    // The kinetic energy is about 2300. Twice the time step gives four times the error of the
    // Verlet method.
    assert!(fine < 1.2, "{fine}");
    assert!((3.0..5.5).contains(&(coarse / fine)), "{coarse} {fine}");
}

fn final_bytes(cfg: &SimulationConfig, steps: u32, threads: usize) -> (Vec<u8>, u64) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.unwrap().install(|| {
        let mut sim = CpuSimulation::try_new(cfg, 5).unwrap();
        sim.step(steps);
        let builds = sim.neighbor_list_builds().unwrap_or(0);
        (sim.engine_state().to_bytes(), builds)
    })
}

fn at_constant_pressure() -> SimulationConfig {
    let mut cfg = alloy();
    let s = &mut cfg.simulation;
    s.integrator = IntegratorMode::Langevin;
    s.target_velocity = 18.0;
    s.langevin_gamma = 5.0;
    s.barostat = BarostatMode::CellRescale;
    s.target_pressure = 100.0;
    s.barostat_tau = 0.05;
    s.compressibility = 1e-3;
    s.barostat_every = 4;
    s.size = [4.05; 3].into();
    cfg
}

#[test]
fn the_neighbor_list_leaves_no_trace_in_a_metal() {
    let mut reacting = alloy();
    reacting.particles[1].def.convert_to = Some(ConversionDef {
        target_type: "Cu".into(),
        chance: 0.05,
    });
    reacting.simulation.conversion_rate = 5;
    for (name, cfg) in [
        ("alloy", alloy()),
        ("pressure", at_constant_pressure()),
        ("conversion", reacting),
    ] {
        let run = |skin: f32, threads: usize| {
            let mut cfg = cfg.clone();
            cfg.simulation.neighbor_skin = skin;
            final_bytes(&cfg, 40, threads)
        };
        let (reference, builds) = run(1e-4, 4);
        assert!(builds > 40, "{name}: {builds}");
        for (skin, threads) in [(0.04, 1), (0.1, 3)] {
            let (state, builds) = run(skin, threads);
            assert!(state == reference, "{name}: skin {skin}, {threads} threads");
            assert!(builds < 40, "{name}: {builds}");
        }
        // Without a list the order of the sums differs, not the physics.
        let plain = final_bytes(&cfg, 40, 2);
        assert!(plain.0 != reference && plain == final_bytes(&cfg, 40, 5));
    }
}

#[test]
fn the_list_and_the_cells_give_the_same_forces() {
    let mut sim = CpuSimulation::new(&alloy(), 8);
    sim.step(20);
    let mut cfg = alloy();
    cfg.simulation.neighbor_skin = 0.1;
    let listed = CpuSimulation::from_snapshot(&cfg, &sim.snapshot(), 8).unwrap();
    let sorted = |sim: &CpuSimulation| {
        let mut p = sim.engine_state().particles;
        p.sort_by_key(|p| p.orig_id());
        p
    };
    for (a, b) in sorted(&sim).iter().zip(sorted(&listed)) {
        for (x, y) in a.force_pot.iter().zip(b.force_pot) {
            assert!((x - y).abs() < 2e-3, "{x} and {y}");
        }
        let slopes = [a, &b].map(|p| f32::from_bits(p.meta[3]));
        assert!(slopes[0] < 0.0 && (slopes[0] / slopes[1] - 1.0).abs() < 3e-7);
    }
    let (a, b) = (sim.pressure_tensor().0, listed.pressure_tensor().0);
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-2, "{x} and {y}");
    }
}

#[test]
fn a_restored_run_continues_with_the_same_bits() {
    for skin in [0.0, 0.1] {
        for mut cfg in [alloy(), at_constant_pressure()] {
            cfg.simulation.neighbor_skin = skin;
            let mut whole = CpuSimulation::new(&cfg, 9);
            whole.step(23);
            let (saved, stress) = (whole.engine_state(), whole.pressure_tensor());
            whole.step(30);
            let mut resumed = CpuSimulation::new(&cfg, 9);
            resumed.restore_engine_state(&saved).unwrap();
            assert_eq!(resumed.pressure_tensor(), stress);
            resumed.step(30);
            assert!(resumed.engine_state().to_bytes() == whole.engine_state().to_bytes());
        }
    }
}

/// A conversion changes the bonds of the atom itself and the densities of all its neighbors.
#[test]
fn a_conversion_refreshes_the_densities_before_the_next_kick() {
    for skin in [0.0, 0.1] {
        let mut cfg = alloy();
        cfg.simulation.neighbor_skin = skin;
        cfg.simulation.conversion_rate = 1;
        cfg.particles[1].def.convert_to = Some(ConversionDef {
            target_type: "Cu".into(),
            chance: 1.0,
        });
        let mut sim = CpuSimulation::new(&cfg, 6);
        assert!(sim.snapshot().types.contains(&1));
        sim.step(1);
        let snap = sim.snapshot();
        assert!(!snap.types.contains(&1));
        let fresh = CpuSimulation::from_snapshot(&cfg, &snap, 6).unwrap();
        for (a, b) in snap.forces.iter().zip(fresh.snapshot().forces) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 2e-3, "{x} and {y}");
            }
        }
    }
}

/// The virial theorem links the pressure of a barostat run to the target.
#[test]
fn the_barostat_moves_the_box_to_the_target_pressure() {
    let mut cfg = at_constant_pressure();
    cfg.simulation.neighbor_skin = 0.08;
    cfg.simulation.thermostat = ThermostatMode::None;
    let mut sim = CpuSimulation::new(&cfg, 2);
    let start = sim.pressure_tensor().mean(true);
    sim.step(300);
    let mut mean = 0.0f64;
    for _ in 0..200 {
        sim.step(2);
        mean += sim.pressure_tensor().mean(true) / 200.0;
    }
    let counts = sim.barostat_counts();
    assert!(counts.accepted * 2 > counts.attempted, "{counts:?}");
    assert!((mean - 100.0).abs() < 40.0, "{start} became {mean}");
    assert!((start - 100.0).abs() > 100.0, "{start}");
}
