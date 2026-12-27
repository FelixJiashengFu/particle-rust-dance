//! Electrostatics, metals, canonical velocity rescaling and FIRE with a list. Their passes must
//! neither be left out nor leave a trace of the list.

use hive_core::{
    BarostatMode, CpuSimulation, EngineState, IntegratorMode, PressureTensor, RuntimeOverrides,
    SimulationConfig, ThermostatMode,
};
use hive_gpu::GpuSimulation;

use super::invariance::expect_no_trace;
use super::parity::expect_the_same_forces;
use super::{builds, config, constant_energy, engine, state, with_skin, LJ};

const SALT: &str = include_str!("../../../../tools/examples/molten-salt.yml");
const PLANE: &str = include_str!("../../../../tools/examples/planar-ions.yml");
const COPPER: &str = include_str!("../../../../tools/examples/metals/copper.yml");
const ALLOY: &str = include_str!("../../../../tools/examples/metals/copper-nickel.yml");
const RESCALE: &str = include_str!("../../../../tools/examples/velocity-rescale.yml");
const QUENCH: &str = include_str!("../../../../tools/examples/fire-quench.yml");

/// Electrostatics for the alloy, whose species get opposite charges.
const CHARGED: &str = r#"
electrostatics: { method: ewald, constant: 14.4, cutoff: 8.4, tolerance: 1.0e-3 }
"#;

fn rescaled(c: &mut SimulationConfig) {
    let s = &mut c.simulation;
    s.integrator = IntegratorMode::VelocityVerlet;
    s.thermostat = ThermostatMode::VelocityRescale;
    s.thermostat_tau = 0.1;
    s.remove_drift = 3;
}

fn pressed(c: &mut SimulationConfig) {
    let s = &mut c.simulation;
    s.barostat = BarostatMode::CellRescale;
    s.target_pressure = 5.0;
    s.barostat_tau = 0.2;
    s.barostat_every = 5;
}

fn fixed_volume(c: &mut SimulationConfig) {
    c.simulation.barostat = BarostatMode::None;
}

fn with_method(yaml: &str, method: &str) -> String {
    let changed = yaml.replace("method: ewald", &format!("method: {method}"));
    assert_ne!(changed, yaml);
    changed.replace("tolerance: 1.0e-4", "")
}

fn charged_alloy() -> SimulationConfig {
    config(&format!("{ALLOY}{CHARGED}"), |c| {
        fixed_volume(c);
        c.particles[0].def.charge = 0.3;
        c.particles[1].def.charge = -0.3;
    })
}

fn salts() -> Vec<(&'static str, SimulationConfig)> {
    let plain = |method| config(&with_method(SALT, method), |_| {});
    vec![
        ("salt", config(SALT, |_| {})),
        ("planar salt", config(PLANE, constant_energy)),
        ("reaction field", plain("reactionField")),
        ("damped shifted force", plain("dampedShiftedForce")),
        (
            "compensated salt",
            config(SALT, |c| c.simulation.compensated_drift = true),
        ),
        (
            "salt at constant pressure",
            config(SALT, |c| {
                rescaled(c);
                pressed(c);
            }),
        ),
    ]
}

fn metals() -> Vec<(&'static str, SimulationConfig)> {
    vec![
        ("copper", config(COPPER, |_| {})),
        (
            "copper at constant energy",
            config(COPPER, |c| {
                fixed_volume(c);
                constant_energy(c);
                c.simulation.init_temperature = Some(0.05);
            }),
        ),
        ("alloy", config(ALLOY, rescaled)),
        ("charged alloy", charged_alloy()),
    ]
}

fn systems() -> Vec<(&'static str, SimulationConfig)> {
    let mut all = salts();
    all.extend(metals());
    all.push(("rescaling", config(RESCALE, rescaled)));
    all
}

#[test]
fn the_list_leaves_no_trace_in_salts() {
    for (name, cfg) in salts() {
        expect_no_trace(name, &cfg, 60);
    }
}

#[test]
fn the_list_leaves_no_trace_in_metals() {
    for (name, cfg) in metals() {
        expect_no_trace(name, &cfg, 45);
    }
}

#[test]
fn the_list_leaves_no_trace_with_velocity_rescaling() {
    expect_no_trace("rescaling", &config(RESCALE, rescaled), 90);
    // Without a thermostat the drift removal alone books energy.
    let drift = config(LJ, |c| {
        constant_energy(c);
        c.simulation.remove_drift = 2;
    });
    expect_no_trace("drift removal", &drift, 60);
}

fn searches() -> Vec<(&'static str, SimulationConfig)> {
    let search = |c: &mut SimulationConfig| {
        fixed_volume(c);
        c.simulation.integrator = IntegratorMode::Fire;
        c.simulation.thermostat = ThermostatMode::None;
        c.simulation.force_tolerance = Some(1e-3);
        c.simulation.initial_cell = None;
    };
    vec![
        ("quench", config(QUENCH, |_| {})),
        (
            "salt",
            config(SALT, |c| {
                search(c);
                c.simulation.initial_core_scale = Some(0.8);
            }),
        ),
        (
            "alloy",
            config(ALLOY, |c| {
                search(c);
                c.simulation.initial_core_scale = Some(0.7);
            }),
        ),
    ]
}

#[test]
fn the_list_leaves_no_trace_in_a_search_for_a_minimum() {
    for (name, cfg) in searches() {
        let run = |skin: f32, capacity, passes: &[u32]| {
            let mut sim = engine(&with_skin(&cfg, skin));
            sim.set_neighbor_row_capacity(capacity).expect("rows");
            passes.iter().for_each(|&passes| sim.step(passes));
            (state(&sim), builds(&sim))
        };
        let (reference, always) = run(1e-3, None, &[150]);
        for (skin, capacity) in [(0.1, None), (0.35, Some(3)), (0.8, Some(40))] {
            let (bits, times) = run(skin, capacity, &[1, 60, 2, 87]);
            assert!(bits == reference, "{name}: skin {skin}");
            assert!(times < always, "{name}: {times} of {always}");
        }
    }
}

#[test]
fn a_search_ends_at_the_same_minimum_as_on_the_cpu() {
    let cfg = config(QUENCH, |c| c.simulation.neighbor_skin = 0.3);
    let mut gpu = engine(&cfg);
    let mut cpu = CpuSimulation::try_new(&cfg, 5).expect("engine");
    gpu.step(6000);
    cpu.step(6000);
    let found = gpu.minimization().expect("state").expect("a search");
    assert!(found.max_force <= 0.01, "{found:?}");
    let expected = cpu.minimization().expect("a search");
    assert!(expected.max_force <= 0.01, "{expected:?}");
    // Different paths can end in different minima, so only the kind of result is compared.
    let energy = f64::from(gpu.readback_stats().expect("stats").sum_pe);
    let reference = f64::from(cpu.stats().sum_pe);
    assert!(
        (energy / reference - 1.0).abs() < 0.03,
        "{energy} {reference}"
    );
    // Nothing moves any more.
    let positions = |sim: &GpuSimulation| sim.readback_snapshot().expect("frame").positions;
    let before = positions(&gpu);
    gpu.step(300);
    assert_eq!(positions(&gpu), before);
}

#[test]
fn forces_agree_with_the_cells_and_the_cpu() {
    for (name, cfg) in systems() {
        expect_the_same_forces(name, &cfg);
    }
}

/// The tensor has parts that the pair loop does not see: the reciprocal sum and the slopes.
#[test]
fn pressure_tensors_agree_with_the_cells_and_the_cpu() {
    for (name, cfg) in systems() {
        let mut source = engine(&cfg);
        source.step(40);
        let frame = source.readback_snapshot().expect("frame");
        let tensor = |cfg: &SimulationConfig| {
            let mut sim = GpuSimulation::new_headless_from_snapshot(cfg, &frame).expect("engine");
            sim.restart_from_snapshot(cfg, &frame, 5).expect("restart");
            sim.pressure_tensor().expect("tensor").0
        };
        let listed_cfg = with_skin(&cfg, 0.4);
        let listed = tensor(&listed_cfg);
        let cpu = CpuSimulation::from_snapshot(&listed_cfg, &frame, 5).expect("engine");
        let references = [tensor(&cfg), cpu.pressure_tensor().0];
        let volume = {
            let s = &listed_cfg.simulation;
            s.size.volume_f64(s.three_dimensions)
        };
        let scale = 2e-5 * f64::from(source.particle_count()) / volume;
        for reference in references {
            let largest = reference.iter().fold(1.0f64, |a, b| a.max(b.abs()));
            for (x, y) in listed.iter().zip(reference) {
                let error = (x - y).abs();
                assert!(error < scale.max(2e-5 * largest), "{name}: {x} and {y}");
            }
        }
    }
}

#[test]
fn recorded_tensors_match_those_found_after_stopping() {
    let bits = |series: &[PressureTensor]| -> Vec<_> {
        series.iter().map(|p| p.0.map(f64::to_bits)).collect()
    };
    for (name, cfg) in [
        ("salt", config(SALT, |c| c.simulation.neighbor_skin = 0.4)),
        ("alloy", with_skin(&charged_alloy(), 0.4)),
    ] {
        let mut whole = Vec::new();
        let mut sim = engine(&cfg);
        sim.step_recording_stress(60, 5, &mut whole)
            .expect("series");
        let mut single = Vec::new();
        let mut stopped = engine(&cfg);
        for _ in 0..12 {
            stopped.step(5);
            single.push(stopped.pressure_tensor().expect("tensor"));
        }
        assert_eq!(bits(&whole), bits(&single), "{name}");
        assert!(state(&sim) == state(&stopped), "{name}");
    }
}

#[test]
fn restored_runs_continue_with_the_same_bits() {
    for (name, cfg) in systems().into_iter().chain(searches()) {
        let cfg = with_skin(&cfg, 0.4);
        let mut whole = engine(&cfg);
        whole.step(33);
        let saved = state(&whole);
        whole.step(40);
        let mut resumed = engine(&cfg);
        resumed.step(3);
        let parsed = EngineState::from_bytes(&saved).expect("round trip");
        resumed.restore_engine_state(&parsed).expect("restore");
        assert!(
            state(&resumed) == saved,
            "{name}: restoring changed the state"
        );
        resumed.step(40);
        assert!(state(&resumed) == state(&whole), "{name}");
    }
}

/// The buffers and pipelines of these features depend on whether there is a list.
#[test]
fn overrides_switch_the_list_on_and_off() {
    for (name, cfg) in systems()
        .into_iter()
        .filter(|(_, c)| c.simulation.barostat.is_none())
    {
        let mut before = engine(&cfg);
        before.step(20);
        let frame = before.readback_snapshot().expect("frame");
        let run = |skin: Option<f32>, start: &SimulationConfig| {
            let mut sim = GpuSimulation::new_headless_from_snapshot(start, &frame).expect("engine");
            sim.restart_from_snapshot(start, &frame, 5)
                .expect("restart");
            if let Some(skin) = skin {
                let mut overrides = RuntimeOverrides::default();
                overrides.set_param("simulation.neighborSkin", skin);
                sim.update_overrides(&overrides).expect("switch");
            }
            sim.step(30);
            let frame = sim.readback_snapshot().expect("frame");
            (
                frame.positions,
                frame.forces,
                sim.neighbor_list().expect("counters"),
            )
        };
        let (positions, forces, list) = run(Some(0.4), &cfg);
        assert!(list.is_some(), "{name}");
        let direct = run(None, &with_skin(&cfg, 0.25));
        assert!(
            (positions, forces) == (direct.0, direct.1),
            "{name}: switched on"
        );
        let (positions, forces, list) = run(Some(0.0), &with_skin(&cfg, 0.4));
        assert!(list.is_none(), "{name}");
        let direct = run(None, &cfg);
        assert!(
            (positions, forces) == (direct.0, direct.1),
            "{name}: switched off"
        );
    }
}

/// Reactions change the charges, so the structure factors have to be found anew.
#[test]
fn products_feel_their_new_charges_at_once() {
    let mut cfg = config(SALT, |c| c.simulation.neighbor_skin = 0.4);
    let swap = "particles: { Cation: {}, Anion: {} }
reactions:
  - { reactants: [Cation, Anion], products: [Anion, Cation], cutoff: 1.2, probability: 0.05 }
";
    cfg.reactions = hive_core::parse_yaml_config(swap).expect("yaml").reactions;
    cfg.simulation.conversion_rate = 7;
    hive_core::ensure_valid_config(&cfg).expect("valid configuration");
    let mut reacted = engine(&cfg);
    let before = reacted.readback_snapshot().expect("frame").types;
    reacted.step(7);
    let frame = reacted.readback_snapshot().expect("frame");
    assert_ne!(frame.types, before);
    let mut fresh = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    fresh
        .restart_from_snapshot(&cfg, &frame, 5)
        .expect("restart");
    let expected = fresh.readback_snapshot().expect("frame");
    assert_eq!(frame.forces, expected.forces);
    assert_eq!(frame.potential_energies, expected.potential_energies);
}

/// The thermostat must act, and what it does must be in the books.
#[test]
fn velocity_rescaling_heats_and_books_the_heat() {
    let cfg = config(RESCALE, |c| {
        rescaled(c);
        c.simulation.neighbor_skin = 0.4;
        c.simulation.dt = 0.002;
        c.simulation.init_temperature = Some(0.3);
    });
    let mut sim = engine(&cfg);
    let start = sim.conserved_energy().expect("readback").expect("booked");
    sim.step(1500);
    let n = f64::from(sim.particle_count());
    let stats = sim.readback_stats().expect("stats");
    let temperature = 2.0 * f64::from(stats.sum_ke) / (3.0 * n);
    assert!((0.85..1.15).contains(&temperature), "{temperature}");
    let exchange = sim.energy_exchange().expect("readback").expect("booked");
    assert!(exchange.total() / n > 0.5, "{exchange:?}");
    let end = sim.conserved_energy().expect("readback").expect("booked");
    assert!(((end - start) / n).abs() < 3e-3, "{start} {end}");
}

/// The engine itself refuses what the check of a file would refuse, at every way in.
#[test]
fn unsound_combinations_are_refused_everywhere() {
    let sound = config(RESCALE, |c| {
        rescaled(c);
        c.simulation.neighbor_skin = 0.4;
    });
    let mut pressed_search = sound.clone();
    pressed(&mut pressed_search);
    pressed_search.simulation.remove_drift = 0;
    pressed_search.simulation.integrator = IntegratorMode::Fire;
    let mut kicked = sound.clone();
    kicked.simulation.integrator = IntegratorMode::Langevin;
    let mut wide = config(SALT, |c| c.simulation.neighbor_skin = 0.4);
    wide.electrostatics.as_mut().expect("a block").cutoff = 3.5;
    for (cfg, word) in [
        (&pressed_search, "fixed volume"),
        (&kicked, "removeDrift"),
        (&wide, "cutoff"),
    ] {
        let refusal = GpuSimulation::new_headless(cfg, 1).err().expect(word);
        assert!(refusal.to_string().contains(word), "{refusal:#}");
        let mut running = engine(&sound);
        running.step(5);
        let before = state(&running);
        let refusal = running.reload_config(cfg, 1).expect_err(word);
        assert!(refusal.to_string().contains(word), "{refusal:#}");
        assert!(state(&running) == before, "{word}: the run has changed");
    }
    let mut salt = engine(&config(SALT, |c| c.simulation.neighbor_skin = 0.4));
    salt.step(5);
    let before = state(&salt);
    let mut overrides = RuntimeOverrides::default();
    overrides.set_param("electrostatics.cutoff", 3.5);
    let refusal = salt.update_overrides(&overrides).expect_err("too long");
    assert!(refusal.to_string().contains("cutoff"), "{refusal}");
    assert!(state(&salt) == before);
}

/// Without a drift at the start the removal has nothing to do, and nobody would miss it.
#[test]
fn a_moving_fluid_is_stopped_and_the_energy_is_booked() {
    let cfg = config(RESCALE, |c| {
        constant_energy(c);
        c.simulation.remove_drift = 4;
        c.simulation.neighbor_skin = 0.4;
    });
    let mut frame = engine(&cfg).readback_snapshot().expect("frame");
    let speed = 0.5;
    for v in &mut frame.velocities {
        v[0] += speed;
    }
    let mut sim = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    sim.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
    // Total momentum along x and total mass
    let motion = |sim: &GpuSimulation| {
        let frame = sim.readback_snapshot().expect("frame");
        let mut sums = (0.0, 0.0);
        for (v, &kind) in frame.velocities.iter().zip(&frame.types) {
            let mass = f64::from(cfg.particles[kind as usize].def.mass);
            sums = (sums.0 + mass * f64::from(v[0]), sums.1 + mass);
        }
        sums
    };
    sim.step(3);
    let (momentum, mass) = motion(&sim);
    assert!(
        (momentum / mass - f64::from(speed)).abs() < 1e-3,
        "{momentum}"
    );
    sim.step(1);
    let (left, _) = motion(&sim);
    assert!((left / mass).abs() < 1e-6, "{left}");
    let booked = sim.energy_exchange().expect("readback").expect("booked");
    let expected = -0.5 * momentum * momentum / mass;
    let error = (booked.total() / expected - 1.0).abs();
    assert!(error < 1e-3, "{booked:?} instead of {expected}");
}

/// The force on an atom with a few neighbors near the end of the window depends on the square root
/// of a tiny density, which needs the lowest digits of the sum.
#[test]
fn nearly_free_atoms_have_the_energy_that_the_cpu_finds() {
    let cfg = config(COPPER, |c| {
        fixed_volume(c);
        c.simulation.size = [60.0; 3].into();
        c.simulation.count = 108;
        c.simulation.initial_cell = None;
        c.simulation.neighbor_skin = 0.4;
    });
    let mut frame = engine(&cfg).readback_snapshot().expect("frame");
    // Groups of four atoms. Three of them are 8.45 to 8.65 away from the first one.
    for (i, p) in frame.positions.iter_mut().enumerate() {
        let group = i / 4;
        let corner = [group % 3, (group / 3) % 3, group / 9].map(|k| 3.0 + 20.0 * k as f32);
        let distance = 8.45 + 0.0018 * i as f32;
        *p = corner;
        if i % 4 > 0 {
            p[i % 4 - 1] += distance;
        }
    }
    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    gpu.restart_from_snapshot(&cfg, &frame, 5).expect("restart");
    let cpu = CpuSimulation::from_snapshot(&cfg, &frame, 5).expect("engine");
    let (listed, expected) = (gpu.readback_snapshot().expect("frame"), cpu.snapshot());
    let energies = listed.potential_energies.iter();
    let mut smallest = f32::MAX;
    for (x, y) in energies.zip(&expected.potential_energies) {
        smallest = smallest.min(y.abs());
        assert!((x - y).abs() < 2e-3 * y.abs(), "{x} and {y}");
    }
    assert!((1e-7..1e-3).contains(&smallest), "{smallest}");
}
