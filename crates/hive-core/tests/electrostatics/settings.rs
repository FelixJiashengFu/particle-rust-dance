//! The YAML block, its parameter paths and the messages about it.

use hive_core::potentials::PairCutoff;
use hive_core::{
    canonicalize_param_path, parse_yaml_config, serialize_yaml_config, validate_config,
    ElectrostaticsMethod, SimulationConfig, ValidationLevel,
};

const SALT: &str = include_str!("../../../../tools/examples/molten-salt.yml");

fn with(edits: &[(&str, &str)]) -> SimulationConfig {
    // Git may check the example out with the line ends of Windows.
    let salt = SALT.replace("\r\n", "\n");
    let text = edits.iter().fold(salt, |text, (from, to)| {
        assert!(text.contains(from), "{from}");
        text.replace(from, to)
    });
    parse_yaml_config(&text).expect("yaml")
}

fn messages(config: &SimulationConfig, level: ValidationLevel) -> Vec<String> {
    let messages = validate_config(config).into_iter();
    let chosen = messages.filter(|m| m.level == level);
    chosen.map(|m| m.message).collect()
}

#[test]
fn the_block_has_defaults_and_survives_saving() {
    let config = with(&[]);
    let e = config.electrostatics.as_ref().expect("block");
    assert_eq!(e.method, ElectrostaticsMethod::Ewald);
    assert_eq!((e.constant, e.cutoff, e.tolerance), (30.0, 3.0, 1e-4));
    assert_eq!((e.alpha, e.kmax, e.dielectric), (None, None, None));

    let short = with(&[
        ("  constant: 30.0 ", "  #"),
        ("  tolerance: 1.0e-4 ", "  #"),
    ]);
    let e = short.electrostatics.as_ref().expect("block");
    assert_eq!((e.constant, e.tolerance), (1.0, 1e-4));

    let tagged = with(&[
        ("  constant: 30.0 ", "  constant: !param;min=1;max=90 30.0 "),
        (
            "  tolerance: 1.0e-4 ",
            "  tolerance: 1.0e-4\n  alpha: !param;min=0.5;max=2 1.1\n  kmax: 9 #",
        ),
    ]);
    for config in [config, short, tagged] {
        let saved = serialize_yaml_config(&config).expect("serialize");
        let reopened = parse_yaml_config(&saved).expect("saved file");
        assert_eq!(reopened, config, "{saved}");
    }
    // Files without charges stay as they were.
    let plain = parse_yaml_config(include_str!("../../../../tools/examples/lj-fluid.yml"));
    let saved = serialize_yaml_config(&plain.expect("example")).expect("serialize");
    assert!(!saved.contains("electrostatics"));
}

#[test]
fn unknown_keys_and_methods_are_errors() {
    for (from, to) in [
        ("  cutoff: 3.0 ", "  cutof: 3.0 "),
        (
            "  tolerance: 1.0e-4 ",
            "  tolerance: 1.0e-4\n  accuracy: 2 #",
        ),
        ("  method: ewald ", "  method: pme "),
    ] {
        let text = SALT.replace(from, to);
        assert_ne!(text, SALT);
        let error = parse_yaml_config(&text).expect_err(to);
        assert!(format!("{error:#}").contains("electrostatics"), "{error:#}");
    }
}

#[test]
fn every_scalar_has_a_parameter_path() {
    let mut config = with(&[]);
    for (path, value) in [
        ("electrostatics.constant", 12.0),
        ("electrostatics.cutoff", 2.5),
        ("electrostatics.tolerance", 1e-3),
        ("electrostatics.alpha", 1.25),
        ("electrostatics.kmax", 7.0),
        ("electrostatics.dielectric", 78.0),
    ] {
        let mut changed = config.clone();
        assert!(changed.set_param_by_path(path, value));
        assert_eq!(changed.get_param_by_path(path), Some(value));
        assert!(config.force_parameters_differ(&changed), "{path}");
    }
    let canonical = canonicalize_param_path("electrostatics.KMax", &config);
    assert_eq!(canonical.as_deref(), Some("electrostatics.kmax"));
    assert_eq!(
        canonicalize_param_path("electrostatics.mesh", &config),
        None
    );
    config.electrostatics = None;
    assert!(!config.set_param_by_path("electrostatics.cutoff", 2.0));
}

#[test]
fn settings_that_cannot_work_are_refused() {
    for (edits, expected) in [
        (
            &[("boundary: periodic", "boundary: reflect")][..],
            "needs simulation.boundary Periodic",
        ),
        (
            &[("  cutoff: 3.0 ", "  cutoff: 3.1 ")],
            "simulation.minGridSize",
        ),
        (
            &[
                ("  cutoff: 3.0 ", "  cutoff: 4.7 "),
                ("minGridSize: 3.0", "minGridSize: 5.0"),
            ],
            "below half of every periodic box edge",
        ),
        (
            &[("tolerance: 1.0e-4", "tolerance: 0")],
            "electrostatics.tolerance",
        ),
        (
            &[("  constant: 30.0 ", "  constant: -1 ")],
            "electrostatics.constant",
        ),
        (&[("tolerance: 1.0e-4", "kmax: 0")], "electrostatics.kmax"),
        (
            &[("tolerance: 1.0e-4", "kmax: 200")],
            "more than the limit of",
        ),
        (&[("tolerance: 1.0e-4", "alpha: 0")], "electrostatics.alpha"),
        (
            &[
                ("ewald ", "reactionField "),
                ("tolerance: 1.0e-4", "dielectric: 0.5"),
            ],
            "electrostatics.dielectric",
        ),
    ] {
        let config = with(edits);
        let errors = messages(&config, ValidationLevel::Error);
        assert!(
            errors.iter().any(|m| m.contains(expected)),
            "{expected}: {errors:?}"
        );
        // The engine refuses them as well when a caller skips the validation.
        let direct = config.try_to_gpu_pair_table().expect_err(expected);
        assert!(direct.to_string().contains(expected), "{direct}");
    }
    let mut large = with(&[]);
    large.simulation.initial_cell = None;
    large.simulation.count = 900_000;
    large.simulation.size = [111.0; 3].into();
    large.electrostatics.as_mut().expect("block").tolerance = 1e-2;
    let error = large.try_to_gpu_pair_table().expect_err("too large");
    assert!(error.to_string().contains("wave vectors"), "{error}");
    // Truncated methods work between walls.
    for method in ["reactionField ", "dampedShiftedForce "] {
        let config = with(&[
            ("ewald ", method),
            ("boundary: periodic", "boundary: reflect"),
        ]);
        assert_eq!(
            messages(&config, ValidationLevel::Error),
            Vec::<String>::new()
        );
    }
}

#[test]
fn doubtful_settings_are_pointed_out() {
    let coulomb = "interactions:\n  coulomb:\n    Cation-Anion: { cutoff: 2.5 }";
    for (edits, expected) in [
        (
            &[("charge: 1.0", "charge: 0"), ("charge: -1.0", "charge: 0")][..],
            "no species has a `charge`",
        ),
        (&[("charge: -1.0", "charge: -0.5")], "net charge 128"),
        (&[("interactions:", coulomb)], "count twice"),
        (
            &[("    Cation-Anion: { sigma: 1.0, epsilon: 1.0 }\n", "")],
            "Without a repulsive core they collapse",
        ),
        (&[("tolerance: 1.0e-4", "kmax: 3")], "Increase `kmax`"),
        (&[("tolerance: 1.0e-4", "alpha: 0.3")], "Increase `alpha`"),
        (&[("tolerance: 1.0e-4", "dielectric: 3")], "no effect with"),
        (
            &[
                ("ewald ", "reactionField "),
                ("tolerance: 1.0e-4", "dielectric: 3"),
            ],
            "force jumps at the cutoff",
        ),
        (
            &[
                ("ewald ", "dampedShiftedForce "),
                ("  dT: 0.002", "  dT: 0.002\n  barostat: npt"),
            ],
            "The pressure of `dampedShiftedForce`",
        ),
    ] {
        let config = with(edits);
        assert_eq!(
            messages(&config, ValidationLevel::Error),
            Vec::<String>::new()
        );
        let warnings = messages(&config, ValidationLevel::Warning);
        assert!(
            warnings.iter().any(|m| m.contains(expected)),
            "{expected}: {warnings:?}"
        );
    }
    let info = messages(&with(&[]), ValidationLevel::Info);
    assert!(info.iter().any(|m| m.contains("wave vectors")), "{info:?}");
}

/// The barostat, neighbor lists and switches rely on the range of a table entry.
#[test]
fn every_charged_pair_has_the_cutoff_as_its_range() {
    let mut config = with(&[]);
    config.pairwise.clear();
    let table = config.try_to_gpu_pair_table().expect("table");
    for entry in &table {
        assert_eq!(PairCutoff::from_entry(entry), PairCutoff::Finite(3.0));
        assert_eq!(entry.morse[3], 9.0f32.next_up());
    }
    config.particles[0].def.charge = 0.0;
    let table = config.try_to_gpu_pair_table().expect("table");
    assert_eq!(PairCutoff::from_entry(&table[1]), PairCutoff::Empty);

    // Together with a longer or shorter rule the longest range counts.
    let table = with(&[]).try_to_gpu_pair_table().expect("table");
    assert_eq!(PairCutoff::from_entry(&table[1]), PairCutoff::Finite(3.0));
}
