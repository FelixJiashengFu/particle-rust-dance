use super::super::{EngineChoice, Live, Solver, DEMO};
use super::*;
use hive_core::{
    builtin_presets, gpu_flags, parse_yaml_config, AuxParticleGpu, PairInteractionGpu, ParticleGpu,
    SimUniformsGpu, SpeciesGpu,
};
use std::path::Path;
use std::time::Instant;

fn check_frame(a: &EngineState, b: &EngineState) {
    assert_eq!(a.step, b.step);
    assert_eq!(a.sim_time.to_bits(), b.sim_time.to_bits());
    assert_eq!(a.box_size, b.box_size);
    assert_eq!(a.nose_hoover_xi.to_bits(), b.nose_hoover_xi.to_bits());
    assert_eq!(a.volume_moves, b.volume_moves);
    assert_eq!(a.dynamics, b.dynamics);
    let records = |s: &EngineState| {
        let n = s.particles.len();
        let mut rows = Vec::with_capacity(n);
        for (i, p) in s.particles.iter().enumerate() {
            let aux = s.aux[i].unwrapped_local;
            let carry = if s.aux.len() > n {
                [
                    s.aux[AuxParticleGpu::wrapped_residual_index(n, i)]
                        .unwrapped_local
                        .map(f32::to_bits),
                    s.aux[AuxParticleGpu::unwrapped_residual_index(n, i)]
                        .unwrapped_local
                        .map(f32::to_bits),
                ]
            } else {
                [[0; 4]; 2]
            };
            rows.push((
                p.orig_id(),
                p.type_id(),
                p.cluster_id(),
                p.pos_radius.map(f32::to_bits),
                p.vel_inv_mass.map(f32::to_bits),
                aux[..3].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                carry,
            ));
        }
        rows.sort_unstable_by_key(|r| r.0);
        rows
    };
    let left = records(a);
    let right = records(b);
    assert_eq!(left.len(), right.len());
    for (lhs, rhs) in left.iter().zip(right) {
        assert_eq!(lhs, &rhs, "Frame mismatch at step {}", a.step);
    }
}

fn handover(live: &mut Live, next: EngineChoice, python: Option<&Path>) -> f64 {
    let before = live.gpu.engine_state().unwrap();
    let epoch = live.gpu.sim_epoch();
    let t = Instant::now();
    live.select(next, python).unwrap();
    let dt = t.elapsed().as_secs_f64() * 1000.;
    let after = live.gpu.engine_state().unwrap();
    assert_eq!(live.current(), next);
    assert_eq!(live.gpu.sim_epoch(), epoch);
    check_frame(&before, &after);
    dt
}

#[test]
fn cuda_and_wgpu_are_distinct_and_wgpu_starts_first() {
    use clap::ValueEnum;
    assert_eq!(EngineChoice::ALL.as_slice(), EngineChoice::value_variants());
    assert_eq!(EngineChoice::ALL[0], EngineChoice::default());
    assert_eq!(EngineChoice::default(), EngineChoice::Native);
    for (flag, engine) in [
        ("native", EngineChoice::Native),
        ("wgpu", EngineChoice::Native),
        ("gpu", EngineChoice::Native),
        ("cuda", EngineChoice::Cuda),
        ("cpu-auto", EngineChoice::Auto),
        ("cpu-f64", EngineChoice::Precision),
        ("cpu-yoshida4", EngineChoice::Yoshida),
    ] {
        assert_eq!(EngineChoice::from_str(flag, false).unwrap(), engine);
    }
    assert!(!EngineChoice::Cuda.external());
    for preset in builtin_presets() {
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        assert!(
            supported(&cfg, cfg.simulation.count),
            "Unsupported preset {}",
            preset.id
        );
    }
}

#[test]
fn cuda_rejects_an_incompatible_transfer_before_changing_the_frame() {
    let mut cfg = parse_yaml_config(DEMO).unwrap();
    cfg.simulation.count = 0;
    assert!(!supported(&cfg, 0));
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 42) else {
        return;
    };
    let mut live = Live::new(gpu);
    live.step(3).unwrap();
    let before = live.gpu.engine_state().unwrap().to_bytes();
    assert!(live.select(EngineChoice::Cuda, None).is_err());
    assert_eq!(live.current(), EngineChoice::Native);
    assert!(live.gpu.engine_state().unwrap().to_bytes() == before);
    live.step(1).unwrap();
    assert_eq!(live.gpu.step_count(), 4);
}

#[test]
fn cuda_cancelled_initialization_does_not_own_or_rewind_the_source() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let cfg = parse_yaml_config(DEMO).unwrap();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
    live.step(6).unwrap();
    let before = live.gpu.engine_state().unwrap();
    assert!(!live.select_interactive(EngineChoice::Cuda, None).unwrap());
    live.cancel_connection();
    assert_eq!(live.current(), EngineChoice::Native);
    check_frame(&before, &live.gpu.engine_state().unwrap());
    live.step(11).unwrap();
    handover(&mut live, EngineChoice::Cuda, None);
    live.step(2).unwrap();
    handover(&mut live, EngineChoice::Native, None);
    assert_eq!(live.gpu.step_count(), 19);
}

#[test]
fn cuda_handoff_distribution() {
    if std::env::var_os("HIVE_TEST_SWITCH_TIMES").is_none() {
        return;
    }
    for side in [6u32, 10, 16, 20] {
        let mut cfg = parse_yaml_config(DEMO).unwrap();
        let n = side.pow(3);
        let edge = (f64::from(cfg.simulation.size.width) * f64::from(side) / 6.) as f32;
        cfg.simulation.count = n;
        cfg.simulation.size.width = edge;
        cfg.simulation.size.height = edge;
        cfg.simulation.size.depth = edge;
        let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
        live.step(20).unwrap();
        for cycle in 0..=12 {
            let t = handover(&mut live, EngineChoice::Cuda, None);
            live.step(4).unwrap();
            let back = handover(&mut live, EngineChoice::Native, None);
            live.step(4).unwrap();
            let step = live.gpu.step_count();
            assert_eq!(step, 20 + 8 * (cycle + 1));
            eprintln!("SWITCH_DISTRIBUTION n={n} cycle={cycle} in_ms={t:.6} back_ms={back:.6} step={step}");
        }
    }
}

#[test]
fn cuda_special_dynamics_preserve_the_clock_and_model_state() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let mut gpu = GpuSimulation::new_headless(&parse_yaml_config(DEMO).unwrap(), 42).unwrap();
    for name in [
        "fire-quench",
        "velocity-rescale",
        "neighbor-list",
        "switched-morse",
        "molten-salt",
        "planar-ions",
        "compensated-drift",
        "zero-momentum",
        "nose-hoover",
    ] {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/examples")
            .join(format!("{name}.yml"));
        let mut cfg = match name {
            "zero-momentum" | "nose-hoover" => parse_yaml_config(DEMO).unwrap(),
            _ => parse_yaml_config(&std::fs::read_to_string(file).unwrap()).unwrap(),
        };
        if name == "zero-momentum" {
            cfg.simulation.remove_drift = 3;
        }
        if name == "nose-hoover" {
            cfg.simulation.thermostat = hive_core::ThermostatMode::NoseHoover;
        }
        gpu.reload_config(&cfg, 42).unwrap();
        let mut live = Live::new(gpu);
        live.step(2).unwrap();
        let start = live.gpu.engine_state().unwrap();
        handover(&mut live, EngineChoice::Cuda, None);
        let Solver::Cuda(Some(cuda)) = &live.solver else {
            unreachable!()
        };
        let mut a = start.particles.clone();
        let mut b = cuda.frame.particles.clone();
        a.sort_by_key(|p| p.orig_id());
        b.sort_by_key(|p| p.orig_id());
        let metric = a
            .iter()
            .zip(&b)
            .flat_map(|(p, c)| p.force_pot.iter().zip(&c.force_pot))
            .map(|(&x, &y)| f64::from((x - y).abs() / (1. + x.abs().max(y.abs()))))
            .fold(0.0, f64::max);
        eprintln!(
            "CUDA_SPECIAL {name} n={} scaled_force_pe={metric:.7e}",
            a.len()
        );
        assert!(metric < 0.015, "{name} force field changed: {metric}");
        live.step(4).unwrap();
        let frame = live.gpu.engine_state().unwrap();
        assert_eq!(frame.step, 6);
        assert!(frame.stats.sum_pe.is_finite() && frame.stats.sum_virial.is_finite());
        match name {
            "fire-quench" => assert!(
                frame.dynamics.fire.evaluations > start.dynamics.fire.evaluations
                    || frame.dynamics.fire.at_rest()
            ),
            "velocity-rescale" => assert_ne!(
                frame.dynamics.exchange.thermostat,
                start.dynamics.exchange.thermostat
            ),
            "zero-momentum" => {
                for axis in 0..3 {
                    let p: f64 = frame
                        .particles
                        .iter()
                        .map(|p| f64::from(p.vel_inv_mass[axis] / p.vel_inv_mass[3]))
                        .sum();
                    assert!(p.abs() < 0.0001, "momentum {p}");
                }
            }
            _ => {}
        }
        handover(&mut live, EngineChoice::Native, None);
        live.step(1).unwrap();
        assert_eq!(live.gpu.step_count(), 7);
        gpu = live.gpu;
    }
}

#[test]
fn cuda_unavailable_device_keeps_running_the_original_solver() {
    if std::env::var_os("HIVE_TEST_MISSING_CUDA").is_none() {
        return;
    }
    let cfg = parse_yaml_config(DEMO).unwrap();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
    live.step(21).unwrap();
    let before = live.gpu.engine_state().unwrap();
    let error = live.select(EngineChoice::Cuda, None).unwrap_err();
    eprintln!("Expected CUDA selection rejection: {error:#}");
    check_frame(&before, &live.gpu.engine_state().unwrap());
    assert_eq!(live.current(), EngineChoice::Native);
    live.step(2).unwrap();
    assert_eq!(live.gpu.step_count(), 23);
}

#[test]
fn cuda_each_preset_round_trips_and_advances() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let mut gpu = GpuSimulation::new_headless(&parse_yaml_config(DEMO).unwrap(), 42).unwrap();
    for preset in builtin_presets() {
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        gpu.reload_config(&cfg, 42).unwrap();
        let mut live = Live::new(gpu);
        live.step(2).unwrap();
        let time_in = handover(&mut live, EngineChoice::Cuda, None);
        let mut original = live.gpu.engine_state().unwrap().particles;
        let Solver::Cuda(Some(solver)) = &live.solver else {
            unreachable!()
        };
        let mut refreshed = solver.frame.particles.clone();
        original.sort_by_key(|p| p.orig_id());
        refreshed.sort_by_key(|p| p.orig_id());
        let mut largest = 0.0f64;
        for (a, b) in original.iter().zip(&refreshed) {
            for (&x, &y) in a.force_pot.iter().zip(&b.force_pot) {
                let (x, y) = (x as f64, y as f64);
                assert!(x.is_finite() && y.is_finite());
                largest = largest.max((x - y).abs() / (1. + x.abs().max(y.abs())));
            }
        }
        eprintln!(
            "CUDA_SWITCH {} n={} in_ms={:.5} force_pe_scaled={:.7e}",
            preset.id,
            original.len(),
            time_in,
            largest
        );
        assert!(largest < 0.015, "{} force/energy {largest}", preset.id);
        let steps = if cfg.simulation.count > 5000 { 3 } else { 12 };
        live.step(steps).unwrap();
        let next = live.gpu.engine_state().unwrap();
        assert_eq!(next.step, 2 + u64::from(steps));
        assert_eq!(next.particles.len(), original.len());
        assert!(next.particles.iter().all(|p| p
            .pos_radius
            .iter()
            .chain(&p.vel_inv_mass)
            .chain(&p.force_pot)
            .all(|v| v.is_finite())));
        let time_out = handover(&mut live, EngineChoice::Native, None);
        live.step(1).unwrap();
        assert_eq!(live.gpu.step_count(), next.step + 1);
        eprintln!(
            "CUDA_RETURN {} out_ms={:.5} step={} moves={}",
            preset.id,
            time_out,
            live.gpu.step_count(),
            next.volume_moves.attempted
        );
        gpu = live.gpu;
    }
}

#[test]
fn cuda_deterministic_batches_and_restored_periodic_displacements() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    for compensated in [false, true] {
        let mut cfg = parse_yaml_config(DEMO).unwrap();
        cfg.simulation.compensated_drift = compensated;
        let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
        live.step(13).unwrap();
        let start = live.gpu.engine_state().unwrap();
        handover(&mut live, EngineChoice::Cuda, None);
        live.step(1027).unwrap();
        let end = live.gpu.engine_state().unwrap();
        handover(&mut live, EngineChoice::Native, None);
        live.gpu.restore_engine_state(&start).unwrap();
        live.frame_replaced();
        handover(&mut live, EngineChoice::Cuda, None);
        for n in [1, 3, 16, 7, 1000] {
            live.step(n).unwrap();
        }
        let other = live.gpu.engine_state().unwrap();
        check_frame(&end, &other);
        assert_eq!(other.step, 1040);
        assert!(other
            .particles
            .iter()
            .zip(&other.aux)
            .any(|(p, a)| (p.pos_radius[0] - a.unwrapped_local[0]).abs() > 1.));
        handover(&mut live, EngineChoice::Native, None);
    }
}

#[test]
fn cuda_live_edited_frame_is_never_replaced_by_a_stale_device_copy() {
    if std::env::var_os("HIVE_TEST_CUDA").is_none() {
        return;
    }
    let cfg = parse_yaml_config(DEMO).unwrap();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
    handover(&mut live, EngineChoice::Cuda, None);
    live.step(2).unwrap();
    live.gpu.upload_clusters(&[17; 216]);
    live.step(3).unwrap();
    assert!(live
        .gpu
        .engine_state()
        .unwrap()
        .particles
        .iter()
        .all(|p| p.cluster_id() == Some(17)));
    let mut frame = live.gpu.engine_state().unwrap();
    frame.particles[0].vel_inv_mass[0] += 0.1;
    frame.step = 213;
    frame.sim_time = 3.7;
    live.gpu.restore_engine_state(&frame).unwrap();
    live.frame_replaced();
    assert_eq!(live.current(), EngineChoice::Cuda);
    live.step(1).unwrap();
    assert_eq!(live.gpu.step_count(), 214);
    handover(&mut live, EngineChoice::Native, None);
}

#[test]
fn cuda_all_four_gpu_solvers_share_one_uninterrupted_run() {
    if std::env::var_os("HIVE_TEST_FOUR_GPU").is_none() {
        return;
    }
    let path = std::env::var_os("HIVE_ENGINE_TEST_PYTHON").unwrap();
    let cfg = parse_yaml_config(DEMO).unwrap();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 42).unwrap());
    let mut step = 0;
    for choice in [
        EngineChoice::Native,
        EngineChoice::Cuda,
        EngineChoice::Openmm,
        EngineChoice::Lammps,
        EngineChoice::Cuda,
        EngineChoice::Native,
    ] {
        let python = choice.needs_python().then(|| Path::new(&path));
        let dt = handover(&mut live, choice, python);
        if choice != EngineChoice::Native {
            assert!(live.provider().contains("CUDA"), "{}", live.provider());
        }
        eprintln!(
            "GPU_HANDOFF {:?} {} step={step} switch_ms={:.5}",
            choice,
            live.provider(),
            dt
        );
        live.step(80).unwrap();
        step += 80;
        assert_eq!(live.gpu.step_count(), step);
    }
    assert_eq!(step, 480);
}

#[test]
fn cuda_generated_flags_and_headers_match_rust_without_raw_bitmasks() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/studio/engines/cuda");
    let generated = std::fs::read_to_string(dir.join("generated_flags.cuh")).unwrap();
    for table in [
        gpu_flags::PAIR_FLAG_TABLE,
        gpu_flags::INDIV_FLAG_TABLE,
        gpu_flags::COORD_MODE_TABLE,
        gpu_flags::SIM_FLAG_TABLE,
    ] {
        for (name, val) in table {
            let needle = format!("static constexpr unsigned int {name} = {val}u;");
            assert!(generated.contains(&needle), "missing `{needle}`");
        }
    }

    let layout = std::fs::read_to_string(dir.join("layout.cuh")).unwrap();
    macro_rules! check_off {
        ($c:expr, $cf:expr, $t:ty, $rf:ident) => {
            let n = format!(
                "ASSERT_OFFSET({}, {}, {});",
                $c,
                $cf,
                std::mem::offset_of!($t, $rf)
            );
            assert!(layout.contains(&n), "layout.cuh missing `{n}`");
        };
    }
    check_off!("Particle", "pos", ParticleGpu, pos_radius);
    check_off!("Particle", "vel", ParticleGpu, vel_inv_mass);
    check_off!("Particle", "force", ParticleGpu, force_pot);
    check_off!("Particle", "meta", ParticleGpu, meta);
    check_off!("Species", "color", SpeciesGpu, color);
    check_off!("Species", "phys", SpeciesGpu, phys);
    check_off!("Species", "convert", SpeciesGpu, convert_meta);
    check_off!("Species", "rate", SpeciesGpu, convert_params);
    check_off!("Species", "gravity", SpeciesGpu, gravity_vec);
    check_off!("Species", "electric", SpeciesGpu, electric_vec);
    check_off!("Species", "magnetic", SpeciesGpu, magnetic_vec);
    check_off!("Species", "vortex", SpeciesGpu, vortex_params);
    check_off!("Species", "trap", SpeciesGpu, trap_params);
    check_off!("Pair", "meta", PairInteractionGpu, meta);
    check_off!("Pair", "coul", PairInteractionGpu, coulomb);
    check_off!("Uniform", "grid", SimUniformsGpu, grid_cells);
    check_off!("Uniform", "flags", SimUniformsGpu, flags);
    check_off!("Uniform", "dynamics", SimUniformsGpu, dynamics);

    let mut bad = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("cuh") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        assert!(!src.contains("enum Flag"), "{}: enum Flag", path.display());
        for (i, line) in src.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            for target in ["flags.z", "convert.y", "mask"] {
                let mut rest = code;
                while let Some(pos) = rest.find(target) {
                    rest = &rest[pos + target.len()..];
                    let has_num = rest
                        .trim_start()
                        .strip_prefix('&')
                        .is_some_and(|s| s.trim_start().starts_with(|c: char| c.is_ascii_digit()));
                    if has_num {
                        bad.push(format!("{}:{}: {}", path.display(), i + 1, line.trim()));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "Raw CUDA bitmasks:\n{}", bad.join("\n"));
}
