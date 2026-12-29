use super::*;
use hive_core::{parse_yaml_config, CpuEngine, CpuSimulation, RuntimeOverrides};

fn example() -> SimulationConfig {
    parse_yaml_config(DEMO).unwrap()
}

#[test]
fn native_is_always_first_and_an_unsupported_switch_does_not_replace_the_run() {
    assert_eq!(EngineChoice::default(), EngineChoice::Native);
    assert_eq!(EngineChoice::ALL[0], EngineChoice::Native);
    let cfg = parse_yaml_config(hive_core::builtin_presets()[0].yaml).unwrap();
    assert!(external::parameters(&cfg).is_err());
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 42) else {
        eprintln!("No adapter");
        return;
    };
    let mut live = Live::new(gpu);
    assert_eq!(live.current(), EngineChoice::Native);
    live.step(2).unwrap();
    live.select(EngineChoice::Cpu, None).unwrap();
    let before = live.gpu.engine_state().unwrap();
    assert!(live.select(EngineChoice::Openmm, None).is_err());
    assert_eq!(live.current(), EngineChoice::Cpu);
    assert!(before.to_bytes() == live.gpu.engine_state().unwrap().to_bytes());
    live.step(1).unwrap();
    assert_eq!(live.gpu.step_count(), 3);
}

#[test]
fn native_switches_follow_the_same_live_frame_time_and_identity() {
    let cfg = example();
    let Ok(gpu) = GpuSimulation::new_headless(&cfg, 123) else {
        eprintln!("No adapter");
        return;
    };
    let mut live = Live::new(gpu);
    let epoch = live.gpu.sim_epoch();
    let mut steps = 0;
    for choice in [
        EngineChoice::Cpu,
        EngineChoice::Sparse,
        EngineChoice::Direct,
        EngineChoice::Native,
    ] {
        let before = live.gpu.engine_state().unwrap();
        live.select(choice, None).unwrap();
        assert_eq!(live.current(), choice);
        let after = live.gpu.engine_state().unwrap();
        assert_eq!(before.step, after.step);
        assert_eq!(before.sim_time, after.sim_time);
        assert_eq!(live.gpu.sim_epoch(), epoch);
        let ordered = |mut state: hive_core::EngineState| {
            state.particles.sort_by_key(|p| p.orig_id());
            state
                .particles
                .into_iter()
                .map(|p| (p.orig_id(), p.pos_radius, p.vel_inv_mass))
                .collect::<Vec<_>>()
        };
        assert_eq!(ordered(before), ordered(after));
        live.step(3).unwrap();
        steps += 3;
        assert_eq!(live.gpu.step_count(), steps);
        assert_eq!(live.gpu.particle_count(), 216);
    }
}

#[test]
fn the_example_runs_on_both_installed_providers_and_hands_back_to_gpu() {
    let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
        eprintln!("Set HIVE_ENGINE_TEST_PYTHON to exercise the optional packages");
        return;
    };
    let cfg = example();
    let mut live = Live::new(GpuSimulation::new_headless(&cfg, 123).unwrap());
    live.step(4).unwrap();
    let mut reference = CpuSimulation::from_live_state(
        &cfg,
        &cfg,
        &RuntimeOverrides::default(),
        123,
        CpuEngine::Direct,
        live.gpu.engine_state().unwrap(),
    )
    .unwrap();
    for choice in [
        EngineChoice::Openmm,
        EngineChoice::Lammps,
        EngineChoice::Native,
    ] {
        live.select(choice, Some(Path::new(&path))).unwrap();
        assert_eq!(live.current(), choice);
        println!("Using {:?}", live.provider());
        live.step(3).unwrap();
        reference.step(3);
        let mut actual = live.gpu.engine_state().unwrap();
        assert_eq!(actual.step, reference.step_count());
        let mut expected = reference.engine_state();
        actual.particles.sort_by_key(|p| p.orig_id());
        expected.particles.sort_by_key(|p| p.orig_id());
        for (p, q) in actual.particles.iter().zip(&expected.particles) {
            assert_eq!(p.orig_id(), q.orig_id());
            for k in 0..3 {
                assert!((p.pos_radius[k] - q.pos_radius[k]).abs() < 1e-4);
                assert!((p.vel_inv_mass[k] - q.vel_inv_mass[k]).abs() < 1e-4);
            }
        }
        assert!((actual.stats.sum_pe - expected.stats.sum_pe).abs() < 0.01);
    }
}
