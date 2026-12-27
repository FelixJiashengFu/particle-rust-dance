//! Changes of the simulation while a list is in use.

use std::sync::Arc;

use hive_core::{parse_yaml_config, EngineState, RuntimeOverrides, SimulationConfig};
use hive_gpu::engine::request_headless_adapter;
use hive_gpu::{BrushMode, BrushState, GpuSimulation, VisualOptions};

use super::{builds, config, engine, parse_reactions, state, with_skin, LJ, MIXTURE, NPT};

#[test]
fn a_restored_run_continues_with_the_same_bits() {
    let compensated = config(LJ, |c| c.simulation.compensated_drift = true);
    let reacting = config(MIXTURE, |c| c.reactions = parse_reactions());
    for cfg in [
        config(LJ, |_| {}),
        compensated,
        config(NPT, |_| {}),
        reacting,
    ] {
        let cfg = with_skin(&cfg, 0.4);
        let mut whole = engine(&cfg);
        whole.step(73);
        let saved = state(&whole);
        whole.step(90);
        let mut resumed = engine(&cfg);
        resumed.step(3);
        let parsed = EngineState::from_bytes(&saved).expect("round trip");
        resumed.restore_engine_state(&parsed).expect("restore");
        assert!(state(&resumed) == saved, "restoring changed the state");
        resumed.step(90);
        assert!(state(&resumed) == state(&whole), "{}", cfg.name);
    }
}

#[test]
fn a_run_continued_from_a_frame_equals_the_uninterrupted_one() {
    let cfg = config(LJ, |c| c.simulation.neighbor_skin = 0.4);
    let mut whole = engine(&cfg);
    whole.step(70);
    let frame = whole.readback_snapshot().expect("frame");
    whole.step(70);
    let mut continued = GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
    continued
        .restart_from_snapshot(&cfg, &frame, 5)
        .expect("restart");
    continued.step(70);
    let positions = |sim: &GpuSimulation| sim.readback_snapshot().expect("frame").positions;
    assert_eq!(positions(&whole), positions(&continued));
}

/// The products reach farther than the reactants did, so their partners have to be listed anew.
#[test]
fn products_feel_their_new_forces_at_once() {
    let mut reactions = parse_reactions();
    reactions[0].reactants = ["C".into(), "C".into()];
    reactions[0].products = ["A".into(), "A".into()];
    let cfg = config(MIXTURE, |c| {
        c.reactions = reactions;
        c.simulation.neighbor_skin = 0.4;
    });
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

/// Every move that is refused restores a frame whose list may be gone.
#[test]
fn refused_volume_moves_leave_the_list_valid() {
    let cfg = config(NPT, |c| {
        let s = &mut c.simulation;
        s.barostat_every = 3;
        // Moves this large are often refused.
        s.barostat_tau = 0.01;
    });
    let run = |skin: f32| {
        let mut sim = engine(&with_skin(&cfg, skin));
        sim.step(120);
        (state(&sim), sim.barostat_counts())
    };
    let (reference, counts) = run(0.05);
    assert_eq!(counts.attempted, 40);
    assert!((3..38).contains(&counts.accepted), "{counts:?}");
    for skin in [0.12, 0.3, 0.7] {
        let (bits, other) = run(skin);
        assert_eq!(counts, other);
        assert!(bits == reference, "skin {skin}");
    }
}

#[test]
fn overrides_switch_the_list_on_and_off() {
    let cfg = config(LJ, |_| {});
    let mut switched = engine(&cfg);
    switched.step(20);
    assert_eq!(switched.neighbor_list().expect("counters"), None);
    let mut overrides = RuntimeOverrides::default();
    overrides.set_param("simulation.neighborSkin", 0.4);
    switched.update_overrides(&overrides).expect("list");
    switched.step(50);
    let info = switched.neighbor_list().expect("counters").expect("list");
    assert!((1..30).contains(&info.builds), "{info:?}");

    // The same list from the start of the second part gives the same result.
    let mut before = engine(&cfg);
    before.step(20);
    let frame = before.readback_snapshot().expect("frame");
    let listed = with_skin(&cfg, 0.25);
    let mut direct = GpuSimulation::new_headless_from_snapshot(&listed, &frame).expect("engine");
    direct
        .restart_from_snapshot(&listed, &frame, 5)
        .expect("restart");
    direct.step(50);
    assert!(state(&direct) == state(&switched));

    switched
        .update_overrides(&RuntimeOverrides::default())
        .expect("cells");
    assert_eq!(switched.neighbor_list().expect("counters"), None);
    switched.step(5);
    assert!(switched.fault().is_none());
}

#[test]
fn spawned_particles_enter_the_list() {
    let cfg = config(MIXTURE, |c| c.simulation.count = 63);
    let run = |skin: f32| {
        let mut sim = engine(&with_skin(&cfg, skin));
        sim.step(10);
        for k in 0..4 {
            // The buffers have to grow on the way.
            sim.spawn_particle(k % 3, [1.0 + 3.0 * k as f32, 4.0, 5.0], [0.5, 0.0, 0.0]);
            sim.step(12);
        }
        assert_eq!(sim.particle_count(), 67);
        state(&sim)
    };
    assert!(run(0.05) == run(0.6));
}

#[test]
fn rows_grow_when_they_are_too_short() {
    // Nearly all particles sit in one corner, so that the mean density says little.
    let cfg = config(LJ, |c| c.simulation.neighbor_skin = 0.5);
    let mut frame = engine(&cfg).readback_snapshot().expect("frame");
    let edge = 4.0 * cfg.simulation.size.width;
    let wide = config(LJ, |c| {
        c.simulation.neighbor_skin = 0.5;
        c.simulation.size = [edge; 3].into();
    });
    frame.box_size = [edge; 3];
    let mut sim = GpuSimulation::new_headless_from_snapshot(&wide, &frame).expect("engine");
    let start = sim.neighbor_list().expect("counters").expect("list");
    for _ in 0..12 {
        sim.step(20);
        sim.readback_stats().expect("stats");
    }
    let info = sim.neighbor_list().expect("counters").expect("list");
    assert!(info.longest_row > start.row_capacity, "{start:?} {info:?}");
    assert!(info.row_capacity >= info.longest_row, "{info:?}");
}

/// In a cold crystal with strong friction the atoms hardly move, and few lists serve for the
/// whole run.
#[test]
fn a_list_can_live_for_many_steps() {
    let cold = config(LJ, |c| {
        let s = &mut c.simulation;
        s.init_temperature = Some(0.05);
        s.target_velocity = 0.03;
        s.langevin_gamma = 20.0;
    });
    let mut fresh = engine(&with_skin(&cold, 1e-3));
    fresh.step(400);
    let mut kept = engine(&with_skin(&cold, 0.6));
    kept.step(400);
    assert!(builds(&fresh) >= 400);
    assert!(builds(&kept) <= 4, "{}", builds(&kept));
    assert!(state(&fresh) == state(&kept));
}

#[test]
fn an_engine_can_be_loaded_with_and_without_a_list_in_turn() {
    let fluid = config(LJ, |_| {});
    let mixture = with_skin(&config(MIXTURE, |_| {}), 0.4);
    let listed = with_skin(&fluid, 0.4);
    let direct = |cfg: &SimulationConfig| {
        let mut sim = engine(cfg);
        sim.step(40);
        state(&sim)
    };
    let mut used = engine(&mixture);
    used.step(10);
    let frame = {
        let mut other = engine(&listed);
        other.step(25);
        other.readback_snapshot().expect("frame")
    };
    for (cfg, wanted) in [
        (&listed, true),
        (&fluid, false),
        (&mixture, true),
        (&listed, true),
    ] {
        used.reload_config(cfg, 5).expect("reload");
        used.step(40);
        assert_eq!(used.neighbor_list().expect("counters").is_some(), wanted);
        assert!(state(&used) == direct(cfg));
    }
    // An uploaded frame replaces the particles under the list.
    let uploaded = |skin: f32| {
        let mut sim = engine(&with_skin(&fluid, skin));
        sim.step(7);
        sim.upload_snapshot(&frame).expect("upload");
        sim.step(40);
        state(&sim)
    };
    assert!(uploaded(0.05) == uploaded(0.6));
}

/// Drawing bonds sorts the particles, and the colors have to move along with them.
#[test]
fn bonds_and_colors_belong_to_the_present_particles() {
    let cfg = config(
        &format!("{MIXTURE}\nbond_rules:\n  - {{ pair: \"A-B\", cutoff: 1.6 }}\n"),
        |c| c.simulation.neighbor_skin = 0.5,
    );
    let mut sim = engine(&cfg);
    sim.step(45);
    let mut visual = VisualOptions {
        show_bonds: false,
        ..Default::default()
    };
    sim.evaluate_visual_readback(&visual).expect("colors");
    visual.show_bonds = true;
    let (colors, bonds) = sim.evaluate_visual_readback(&visual).expect("bonds");

    assert!(sim.request_snapshot_readback());
    let raw = loop {
        if let Some(raw) = sim.poll_snapshot_readback() {
            break raw;
        }
        std::thread::yield_now();
    };
    let species = cfg.to_gpu_species();
    assert!(species[0].color != species[1].color && species[1].color != species[2].color);
    for (p, color) in raw.particles.iter().zip(&colors) {
        assert_eq!(*color, species[p.type_id() as usize].color);
    }
    // Bonds across a periodic face are not drawn.
    let mut expected = 0;
    for (i, p) in raw.particles.iter().enumerate() {
        for q in &raw.particles[i + 1..] {
            let d: [f32; 3] = std::array::from_fn(|k| p.pos_radius[k] - q.pos_radius[k]);
            let near = d.iter().map(|x| x * x).sum::<f32>() <= 1.6 * 1.6;
            expected += u32::from(near && p.type_id() + q.type_id() == 1);
        }
    }
    assert!(expected > 50);
    assert_eq!(bonds, expected);
}

#[test]
fn the_brush_moves_particles_under_the_list() {
    let cfg = config(LJ, |_| {});
    let brushed = |skin: f32| {
        let mut sim = engine(&with_skin(&cfg, skin));
        for mode in [BrushMode::Attract, BrushMode::Heat, BrushMode::Vortex] {
            sim.set_brush(BrushState {
                mode,
                position: [3.0; 3],
                direction: [0.0, 0.0, 1.0],
                radius: 2.5,
                strength: 20.0,
            });
            sim.step(15);
        }
        state(&sim)
    };
    assert!(brushed(0.05) == brushed(0.6));
}

/// A device whose largest storage buffer holds 13 MiB.
fn small_device() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = request_headless_adapter(&instance).expect("adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: 13 << 20,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .expect("device");
    (Arc::new(device), Arc::new(queue))
}

/// Twice as many rows do not fit, but one more does.
#[test]
fn particles_can_be_added_while_their_rows_fit() {
    let (device, queue) = small_device();
    let cfg = config(LJ, |c| {
        c.simulation.count = 27_000;
        c.simulation.size = [33.8; 3].into();
        c.simulation.neighbor_skin = 0.4;
    });
    let mut sim = GpuSimulation::new_with_device(device, queue, &cfg, 1).expect("engine");
    for id in 27_000..27_003 {
        assert_eq!(sim.spawn_particle(0, [1.0; 3], [0.0; 3]), id);
    }
    assert_eq!(sim.particle_count(), 27_003);
    let list = sim.neighbor_list().expect("counters").expect("list");
    assert!(list.row_capacity > 80, "{list:?}");
    sim.step(5);
    assert!(sim.fault().is_none());
}

/// Tells what to change instead of failing somewhere in the driver.
#[test]
fn a_list_that_does_not_fit_the_device_is_refused() {
    let (device, queue) = small_device();
    let cfg = |skin: f32| {
        config(LJ, |c| {
            c.simulation.count = 64_000;
            c.simulation.size = [45.05; 3].into();
            c.simulation.neighbor_skin = skin;
        })
    };
    let open = |skin| GpuSimulation::new_with_device(device.clone(), queue.clone(), &cfg(skin), 1);
    let mut cells = open(0.0).expect("the cells need no rows");
    let refused = open(0.4).err().expect("too large").to_string();
    assert!(
        refused.contains("neighborSkin") && refused.contains("13 MiB"),
        "{refused}"
    );
    // The running simulation goes on without the list.
    let mut overrides = RuntimeOverrides::default();
    overrides.set_param("simulation.neighborSkin", 0.4);
    assert!(cells.update_overrides(&overrides).is_err());
    cells.step(1);
    assert_eq!(cells.neighbor_list().expect("counters"), None);
}

#[test]
fn models_without_a_list_of_pairs_are_refused() {
    let silicon = include_str!("../../../../presets/12_silicon_cycle.yml");
    let tersoff = include_str!("../../../../presets/05_tersoff_covalent.yml");
    let unbounded = include_str!("../../../../presets/01_morse_liquids.yml");
    for yaml in [silicon, tersoff, unbounded] {
        let mut cfg = parse_yaml_config(yaml).expect("yaml");
        cfg.simulation.count = 64;
        cfg.simulation.neighbor_skin = 0.3;
        let err = GpuSimulation::new_headless(&cfg, 1).err().expect("refused");
        assert!(err.to_string().contains("neighborSkin"), "{err:#}");
    }
}
