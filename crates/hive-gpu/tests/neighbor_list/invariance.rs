//! The same bits for any skin, row length, batch length and interruption.

use hive_core::{BoundaryMode, IntegratorMode, SimulationConfig, ThermostatMode};
use hive_gpu::VisualOptions;

use super::{
    builds, config, constant_energy, engine, parse_reactions, state, with_skin, FIELDS, LJ,
    MIXTURE, NPT,
};

/// Runs `cfg` with several skins and row lengths and expects the same bits each time.
pub fn expect_no_trace(name: &str, cfg: &SimulationConfig, steps: u32) {
    // This skin is too short for a single step, so the list is new every time.
    let mut always = engine(&with_skin(cfg, 1e-3));
    always.step(steps);
    let reference = state(&always);
    assert!(builds(&always) > u64::from(steps), "{name}");
    for (skin, capacity) in [(0.1, None), (0.35, Some(3)), (0.8, None), (0.5, Some(40))] {
        let mut sim = engine(&with_skin(cfg, skin));
        sim.set_neighbor_row_capacity(capacity).expect("rows");
        // Batches of other lengths, with readbacks in between.
        for passes in [1, steps / 3, 2] {
            sim.step(passes);
            sim.readback_stats().expect("stats");
        }
        sim.step(steps - 3 - steps / 3);
        assert!(
            state(&sim) == reference,
            "{name}: skin {skin}, rows of {capacity:?}"
        );
        if skin == 0.8 {
            assert!(
                builds(&sim) < u64::from(steps) / 3,
                "{name}: {}",
                builds(&sim)
            );
        }
    }
}

#[test]
fn the_list_leaves_no_trace_in_a_fluid() {
    expect_no_trace("Langevin", &config(LJ, |_| {}), 120);
    expect_no_trace("constant energy", &config(LJ, constant_energy), 120);
}

#[test]
fn the_list_leaves_no_trace_in_two_dimensions() {
    let flat = config(LJ, |c| {
        let s = &mut c.simulation;
        s.three_dimensions = false;
        s.initial_lattice = false;
        s.count = 200;
        s.initial_core_scale = Some(0.7);
        s.size = [18.0, 16.0, 1.0].into();
        s.integrator = IntegratorMode::Langevin;
        s.target_velocity = 2.0;
    });
    expect_no_trace("2D", &flat, 120);
}

#[test]
fn the_list_leaves_no_trace_between_walls_and_with_compensated_drift() {
    for boundary in [BoundaryMode::Reflect, BoundaryMode::SoftWall] {
        let walls = config(LJ, |c| c.simulation.boundary = boundary);
        expect_no_trace(boundary.label(), &walls, 80);
    }
    let compensated = config(LJ, |c| c.simulation.compensated_drift = true);
    expect_no_trace("compensated", &compensated, 80);
}

#[test]
fn the_list_leaves_no_trace_in_mixtures_with_any_thermostat() {
    for thermostat in [
        ThermostatMode::None,
        ThermostatMode::Berendsen,
        ThermostatMode::NoseHoover,
        ThermostatMode::Langevin,
    ] {
        let mixture = config(MIXTURE, |c| c.simulation.thermostat = thermostat);
        expect_no_trace(thermostat.label(), &mixture, 80);
    }
}

#[test]
fn the_list_leaves_no_trace_with_external_fields() {
    for rotation in [false, true] {
        let cfg = config(&format!("{MIXTURE}{FIELDS}"), |c| {
            c.simulation.magnetic_rotation = rotation;
        });
        assert_eq!(cfg.individual.len(), 5);
        expect_no_trace(&format!("fields, rotation {rotation}"), &cfg, 60);
    }
}

#[test]
fn the_list_leaves_no_trace_at_constant_pressure() {
    let fluid = config(NPT, |c| c.simulation.barostat_every = 5);
    expect_no_trace("constant pressure", &fluid, 60);
}

/// The number of cells changes with the box while the list lives on. Particles without a full row
/// must then still go through the cells that the list was built with.
#[test]
fn short_rows_survive_a_change_of_the_cells() {
    let cfg = config(NPT, |c| {
        let s = &mut c.simulation;
        s.barostat_every = 2;
        s.neighbor_skin = 0.5;
        // Just above three cells of this width, so that a small shrinkage leaves two.
        let width = s.min_grid_size + s.neighbor_skin;
        s.size = [3.004 * width; 3].into();
        s.count = (0.7 * s.size.volume(true)) as u32;
        s.target_pressure = 3.0;
    });
    let run = |capacity| {
        let mut sim = engine(&cfg);
        sim.set_neighbor_row_capacity(capacity).expect("rows");
        let mut cells = Vec::new();
        for _ in 0..80 {
            sim.step(1);
            cells.push(sim.total_cells());
        }
        (state(&sim), builds(&sim), cells)
    };
    let (reference, times, cells) = run(None);
    let changes = cells.windows(2).filter(|pair| pair[0] != pair[1]).count();
    assert!(
        changes > 0 && times < 30,
        "{changes} changes, {times} builds"
    );
    assert!(run(Some(2)).0 == reference);
}

/// The cells decide which of several possible partners reacts, and they grow with the skin. For
/// one skin the result depends on nothing else.
#[test]
fn reactions_do_not_depend_on_rows_or_batches() {
    let cfg = config(MIXTURE, |c| {
        c.reactions = parse_reactions();
        c.simulation.neighbor_skin = 0.4;
    });
    let types = |sim: &hive_gpu::GpuSimulation| sim.readback_snapshot().expect("frame").types;
    let mut whole = engine(&cfg);
    let before = types(&whole);
    whole.step(150);
    assert_ne!(before, types(&whole), "nothing reacted");
    assert!(builds(&whole) < 100, "{}", builds(&whole));
    let mut pieces = engine(&cfg);
    pieces.set_neighbor_row_capacity(Some(2)).expect("rows");
    for passes in [5; 30] {
        // Sorts the particles at a time when the other run does not.
        pieces.pressure_tensor().expect("tensor");
        pieces.step(passes);
    }
    assert!(state(&whole) == state(&pieces));
}

#[test]
fn recording_and_drawing_do_not_change_the_trajectory() {
    let cfg = config(LJ, |c| c.simulation.neighbor_skin = 0.4);
    let mut undisturbed = engine(&cfg);
    undisturbed.step(120);

    let mut watched = engine(&cfg);
    let mut stress = Vec::new();
    watched
        .step_recording_stress(50, 7, &mut stress)
        .expect("stress");
    let mut totals = Vec::new();
    watched
        .step_recording_stats(30, 4, &mut totals)
        .expect("totals");
    assert_eq!((stress.len(), totals.len()), (7, 8));
    let visual = VisualOptions {
        show_bonds: true,
        ..Default::default()
    };
    watched.evaluate_visual_readback(&visual).expect("colors");
    watched.step(10);
    watched.pressure_tensor().expect("tensor");
    watched.step(5);
    watched.ensure_local_count();
    watched.step(25);
    let (a, b) = (undisturbed.readback_snapshot(), watched.readback_snapshot());
    let (a, b) = (a.expect("frame"), b.expect("frame"));
    assert_eq!(a.positions, b.positions);
    assert_eq!(a.velocities, b.velocities);
    assert_eq!(a.forces, b.forces);
}

/// The pressure tensor is a sum in storage order, which must not tell when the list was built.
#[test]
fn recorded_pressures_do_not_depend_on_earlier_builds() {
    let cfg = config(MIXTURE, |c| c.simulation.neighbor_skin = 0.4);
    let mut whole = Vec::new();
    let mut sim = engine(&cfg);
    sim.step_recording_stress(120, 5, &mut whole)
        .expect("series");
    let mut pieces = Vec::new();
    let mut sim = engine(&cfg);
    for _ in 0..40 {
        sim.ensure_local_count();
        sim.step_recording_stress(3, 5, &mut pieces)
            .expect("series");
    }
    assert_eq!(whole.len(), 24);
    let bits = |series: &[hive_core::PressureTensor]| -> Vec<_> {
        series.iter().map(|p| p.0.map(f64::to_bits)).collect()
    };
    assert_eq!(bits(&whole), bits(&pieces));
}

/// Totals sampled within a batch are those found after stopping there.
#[test]
fn recorded_totals_do_not_depend_on_the_list() {
    let series = |skin: f32| {
        let mut sim = engine(&config(LJ, |c| c.simulation.neighbor_skin = skin));
        let mut series = Vec::new();
        sim.step_recording_stats(90, 9, &mut series)
            .expect("totals");
        let bits = |s: hive_core::StatsSample| {
            let s = s.stats;
            [s.sum_v2, s.sum_ke, s.sum_pe, s.sum_virial].map(f32::to_bits)
        };
        series.into_iter().map(bits).collect::<Vec<_>>()
    };
    assert_eq!(series(0.15), series(0.7));
}
