//! Compare both grid paths on one device, from the same checkpoint.
use super::*;
use std::time::Instant;

fn model(n: u32, cells: u32, three_d: bool) -> SimulationConfig {
    let preset = hive_core::builtin_presets()
        .iter()
        .find(|p| p.id == "01_morse_liquids")
        .unwrap();
    let mut cfg = hive_core::parse_yaml_config(preset.yaml).unwrap();
    let s = &mut cfg.simulation;
    s.count = n;
    s.three_dimensions = three_d;
    let edge = cells as f32 * s.min_grid_size;
    s.size.width = edge;
    s.size.height = edge;
    s.size.depth = edge;
    cfg
}

#[test]
fn compact_grid_produces_the_same_records_on_both_sides_of_group_boundaries() {
    let Ok(mut gpu) = GpuSimulation::new_headless(&model(128, 8, false), 42) else {
        eprintln!("No GPU adapter");
        return;
    };
    for (n, cells, three_d) in [
        (17, 2, false),
        (255, 6, true),
        (256, 8, false),
        (257, 6, true),
        (2048, 13, false),
        (4096, 16, false),
    ] {
        let mut cfg = model(n, cells, three_d);
        cfg.simulation.compensated_drift = n == 257;
        let mut outputs = vec![];
        for general in [true, false] {
            gpu.general_grid_only = general;
            gpu.reload_config(&cfg, 42).unwrap();
            assert_eq!(
                gpu.buffers.total_cells,
                cells.pow(if three_d { 3 } else { 2 })
            );
            let before = gpu.engine_state().unwrap().to_bytes();
            gpu.step(7);
            outputs.push((before, gpu.engine_state().unwrap().to_bytes()));
        }
        assert!(
            outputs[0] == outputs[1],
            "grid differs for {n} particles and {cells} cells per edge"
        );
    }
}

#[test]
fn compact_grid_at_both_limits_computes_its_own_offsets() {
    let cfg = model(4096, 16, false);
    let Ok(mut gpu) = GpuSimulation::new_headless(&cfg, 42) else {
        eprintln!("No GPU adapter");
        return;
    };
    assert_eq!(gpu.buffers.total_cells, 256);
    // Make any accidental dispatch of the general scan fail. The compact
    // kernel has its own workgroup scan and must not depend on this plan.
    gpu.buffers.prefix_sum_dispatch.num_l2 = u32::MAX;
    gpu.step(3);
    assert_eq!(gpu.step_count(), 3);
    assert_eq!(gpu.engine_state().unwrap().step, 3);
}

#[test]
#[ignore = "manual A/B throughput measurement on the current GPU"]
fn measure_compact_grid() {
    let mut gpu = GpuSimulation::new_headless(&model(216, 3, true), 42).unwrap();
    println!("Adapter {}", gpu.adapter_name());
    for (n, c, d) in [
        (216, 3, true),
        (1000, 5, true),
        (2048, 13, false),
        (4096, 16, false),
    ] {
        let mut times = [vec![], vec![]];
        let mut digest = None;
        for general in [true, false, false, true, false, true, true, false] {
            gpu.general_grid_only = general;
            gpu.reload_config(&model(n, c, d), 42).unwrap();
            gpu.step(40);
            gpu.readback_stats().unwrap();
            let t = Instant::now();
            gpu.step(600);
            gpu.readback_stats().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.;
            times[usize::from(!general)].push(ms);
            let bytes = gpu.engine_state().unwrap().to_bytes();
            assert!(*digest.get_or_insert_with(|| bytes.clone()) == bytes);
        }
        println!(
            "n={n} 3D={d} conventional={:?} compact={:?}",
            times[0], times[1]
        );
    }
}
