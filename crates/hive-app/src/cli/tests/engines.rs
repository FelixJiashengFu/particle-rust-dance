use super::super::{Cli, Command};
use clap::Parser;

#[test]
fn native_engine_choices_keep_backend_identity() {
    for name in [
        "gpu",
        "cpu",
        "cpu-sparse",
        "cpu-direct",
        "cpu-f64",
        "cpu-yoshida4",
    ] {
        for cmd in ["run", "bench", "sweep", "check-forces"] {
            let args = ["app", cmd, "--preset", "01", "--backend", name];
            let mut args = args.to_vec();
            if cmd == "sweep" {
                args.extend(["--param", "simulation.dT=0.001,0.002", "--out-dir", "out"]);
            }
            Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{cmd} {name}: {e}"));
        }
    }
}

#[test]
fn precision_backends_default_to_a_small_periodic_workload() {
    for mode in ["cpu-f64", "cpu-yoshida4"] {
        let gui = Cli::try_parse_from(["app", "gui", "--engine", mode]).unwrap();
        let Some(Command::Gui(args)) = gui.command else {
            panic!()
        };
        let cfg = crate::resolve_gui_startup(&args).unwrap().loaded.unwrap();
        assert_eq!(cfg.preset_id.as_deref(), Some("32_nve_precision"));
        args.engine.check(&cfg.config, 512).unwrap();
        let bench = Cli::try_parse_from(["app", "bench", "--backend", mode]).unwrap();
        let Some(Command::Bench(args)) = bench.command else {
            panic!()
        };
        assert_eq!(args.counts, [512]);
        let explicit =
            Cli::try_parse_from(["app", "bench", "--backend", mode, "--counts", "216,512"])
                .unwrap();
        let Some(Command::Bench(args)) = explicit.command else {
            panic!()
        };
        assert_eq!(args.counts, [216, 512]);
    }
}
