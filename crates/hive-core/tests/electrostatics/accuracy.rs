//! Forces, energies and pressures against independent references.

use hive_core::electrostatics::EwaldPlan;
use hive_core::force_check::{check, Outcome, Settings};
use hive_core::{ensure_valid_config, CpuSimulation, SimulationConfig};

use crate::common::{energy, forces, rms_difference, Ions};

const CORE: &str = "{ sigma: 0.8, epsilon: 1 }";

/// The same ions with a repulsive core, charges that do not cancel, or both.
fn variant(ions: &Ions, settings: &str, core: bool, cation: f32) -> SimulationConfig {
    let mut config = ions.config(settings);
    config.particles[0].def.charge = cation;
    if core {
        let rules = format!(
            "simulation: {{ count: 1 }}\nparticles: {{ Cation: {{}}, Anion: {{}} }}\ninteractions:\n  wca: {{ Cation-Anion: {CORE}, Cation-Cation: {CORE}, Anion-Anion: {CORE} }}"
        );
        let rules = hive_core::parse_yaml_config(&rules).expect("rules");
        config.pairwise = rules.pairwise;
    }
    config
}

fn audit(sim: &CpuSimulation, name: &str) {
    let frame = sim.snapshot();
    let tensor = sim.pressure_tensor();
    let settings = Settings::default();
    let report = check(sim.config(), &frame, &sim.stats(), Some(tensor), settings).expect("check");
    // A finite dielectric leaves a jump of the force at the cutoff, and a pair that crosses it
    // during a displacement cannot be judged.
    if name.contains("dielectric") {
        assert_ne!(report.outcome, Outcome::Mismatch, "{name}: {report:#?}");
    } else {
        assert_eq!(report.outcome, Outcome::Pass, "{name}: {report:#?}");
    }
}

#[test]
fn every_method_agrees_with_energy_differences_in_double_precision() {
    let methods = [
        "{ method: ewald, cutoff: 1.9, tolerance: 1.0e-5 }",
        "{ method: ewald, cutoff: 1.9, constant: 2.5, alpha: 1.9, tolerance: 1.0e-5 }",
        "{ method: reactionField, cutoff: 1.9, constant: 1.5 }",
        "{ method: reactionField, cutoff: 1.9, dielectric: 5 }",
        "{ method: dampedShiftedForce, cutoff: 1.9 }",
        "{ method: dampedShiftedForce, cutoff: 1.9, alpha: 0 }",
    ];
    for ions in [Ions::rock_salt(2), Ions::checkerboard(3)] {
        let ions = ions.disordered(0.13);
        for settings in methods {
            // The second variant has a net charge, and the first one no rule but the charges.
            for (core, cation) in [(false, 1.0), (true, 1.25)] {
                let config = variant(&ions, settings, core, cation);
                ensure_valid_config(&config).expect("valid configuration");
                let mut sim = ions.simulate_config(&config);
                sim.step(2);
                audit(&sim, &format!("{settings} 3D={} core={core}", ions.three));
            }
        }
    }
}

/// The allowance for the truncation of the sum must not hide a wrong interaction.
#[test]
fn the_force_check_notices_a_wrong_constant_and_a_missing_far_part() {
    let ions = Ions::rock_salt(2).disordered(0.13);
    let ewald = "{ method: ewald, cutoff: 1.9 }";
    let near = "{ method: dampedShiftedForce, cutoff: 1.9 }";
    let slightly = "{ method: ewald, cutoff: 1.9, constant: 1.02 }";
    for (engine, reference, expected) in [
        (ewald, ewald, Outcome::Pass),
        (ewald, slightly, Outcome::Mismatch),
        (near, ewald, Outcome::Mismatch),
    ] {
        let sim = ions.simulate(engine);
        let (frame, tensor) = (sim.snapshot(), Some(sim.pressure_tensor()));
        let config = ions.config(reference);
        let report = check(&config, &frame, &sim.stats(), tensor, Settings::default());
        let outcome = report.expect("check").outcome;
        assert_eq!(outcome, expected, "{engine} against {reference}");
    }
}

#[test]
fn a_box_with_unequal_edges_gives_the_full_pressure_tensor() {
    let mut ions = Ions::rock_salt(3).disordered(0.1);
    ions.edges = [6.9, 6.0, 8.2];
    let config = ions.config("{ method: ewald, cutoff: 2.9, tolerance: 1.0e-5 }");
    audit(&ions.simulate_config(&config), "orthorhombic box");
}

/// The complete `1/r` energy scales as the inverse of all lengths, so that its virial equals it.
#[test]
fn the_virial_of_the_complete_sum_equals_its_energy() {
    for ions in [Ions::rock_salt(3), Ions::checkerboard(4)] {
        let ions = ions.disordered(0.2);
        for cation in [1.0, 1.4] {
            let settings = "{ method: ewald, cutoff: 2.9, tolerance: 1.0e-7 }";
            let sim = ions.simulate_config(&variant(&ions, settings, false, cation));
            let virial = f64::from(sim.stats().sum_virial);
            let energy = energy(&sim);
            assert!(
                ((virial - energy) / energy).abs() < 3e-6,
                "{virial} {energy}"
            );
            let axes = if ions.three { 3.0 } else { 2.0 };
            let volume: f64 = ions.edges[..axes as usize].iter().product();
            let pressure = sim.pressure_tensor();
            let trace: f64 = pressure.0[..3].iter().sum();
            assert!(((trace * volume - energy) / energy).abs() < 3e-6);
        }
    }
}

/// Ewald, Ann. Phys. 369, 253 (1921): the splitting is a matter of convenience.
#[test]
fn the_result_does_not_depend_on_the_splitting() {
    for ions in [Ions::rock_salt(3), Ions::checkerboard(4)] {
        let ions = ions.disordered(0.2);
        let result = |settings: &str| {
            let sim = ions.simulate_config(&variant(&ions, settings, false, 1.3));
            (energy(&sim), forces(&sim))
        };
        let (energy, forces) = result("{ method: ewald, cutoff: 2.9, tolerance: 1.0e-6 }");
        for alpha in [1.4, 1.7, 2.2] {
            let settings =
                format!("{{ method: ewald, cutoff: 2.9, alpha: {alpha}, tolerance: 1.0e-6 }}");
            let (other, moved) = result(&settings);
            let difference = (other - energy).abs() / ions.charges.len() as f64;
            assert!(difference < 1e-5, "alpha {alpha}: {difference:e}");
            let difference = rms_difference(&forces, &moved);
            assert!(difference < 8e-6, "alpha {alpha}: {difference:e}");
        }
    }
}

#[test]
fn a_single_charge_in_its_background_has_the_energy_of_a_wigner_lattice() {
    // Half of ζ = −2.837297479480619 for the unit cube: Ballenegger, Cerdà, Lenz and Holm,
    // J. Chem. Phys. 128, 034109 (2008), https://doi.org/10.1063/1.2816570.
    let ions = Ions {
        positions: vec![[1.3, 2.9, 0.4]],
        charges: vec![1.0],
        edges: [4.0; 3],
        three: true,
    };
    let sim = ions.simulate("{ method: ewald, cutoff: 1.9, tolerance: 1.0e-7 }");
    let expected = -0.5 * 2.837_297_479_480_619 / 4.0;
    assert!((energy(&sim) - expected).abs() < 1e-6, "{}", energy(&sim));
}

#[test]
fn the_estimated_error_is_the_measured_one() {
    for ions in [Ions::rock_salt(3), Ions::checkerboard(6)] {
        // Uncorrelated positions, as the estimate assumes.
        let ions = ions.disordered(3.0);
        let edge = ions.edges[0];
        let cutoff = 0.45 * edge;
        let exact = forces(&ions.simulate(&format!(
            "{{ method: ewald, cutoff: {cutoff}, tolerance: 1.0e-7 }}"
        )));
        let axes = if ions.three { 3 } else { 2 };
        let density = ions.charges.len() as f64 / edge.powi(axes);
        let unit = density.powf(2.0 / f64::from(axes));
        for tolerance in [1e-2, 1e-3, 1e-4] {
            let settings =
                format!("{{ method: ewald, cutoff: {cutoff}, tolerance: {tolerance:e} }}");
            let found = rms_difference(&exact, &forces(&ions.simulate(&settings))) / unit;
            let ratio = found / tolerance;
            assert!(
                (0.5..1.5).contains(&ratio),
                "3D={}: tolerance {tolerance:e}, error {found:e}",
                ions.three
            );
        }
    }
}

/// The part of its own cloud that a charge no longer meets when the wave vectors end early is
/// taken out of the self energy as well. The errors that remain have both signs.
#[test]
fn a_loose_tolerance_does_not_shift_energy_and_pressure() {
    for ions in [Ions::rock_salt(3), Ions::checkerboard(6)] {
        let cutoff = 0.45 * ions.edges[0];
        let n = ions.charges.len() as f64;
        let mut ions = ions;
        let (mut energy_error, mut virial_error) = (0.0, 0.0);
        for _ in 0..60 {
            // Every call moves the ions on from where they are.
            ions = ions.disordered(3.0);
            let result = |tolerance: &str| {
                let sim = ions.simulate(&format!(
                    "{{ method: ewald, cutoff: {cutoff}, tolerance: {tolerance} }}"
                ));
                (energy(&sim), f64::from(sim.stats().sum_virial))
            };
            let (exact, loose) = (result("1.0e-7"), result("3.0e-3"));
            energy_error += (loose.0 - exact.0) / (60.0 * n);
            virial_error += (loose.1 - exact.1) / (60.0 * n);
        }
        let settings = format!("{{ method: ewald, cutoff: {cutoff}, tolerance: 3.0e-3 }}");
        let config = ions.config(&settings);
        let plan = EwaldPlan::for_config(&config).expect("valid").expect("sum");
        let table = plan.table(config.simulation.size.as_array(ions.three));
        let without = [
            table.own_energy + plan.alpha() / std::f64::consts::PI.sqrt(),
            table.own_virial,
        ];
        for (error, shift) in [energy_error, virial_error].iter().zip(without) {
            assert!(error.abs() < 0.3 * shift.abs(), "{error:e} {shift:e}");
        }
    }
}

/// Published random system: Deserno and Holm, J. Chem. Phys. 109, 7678 (1998), appendix D,
/// <https://doi.org/10.1063/1.477414>. The expected values come from an independent sum in double
/// precision for three values of `α` that agree in all digits given here.
#[test]
fn a_published_random_system_is_reproduced() {
    let mut state = 1u32;
    let mut draw = || {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        f64::from((state >> 16) & 0x7fff) / 32_769.0 * 10.0
    };
    let ions = Ions {
        positions: (0..100).map(|_| [draw(), draw(), draw()]).collect(),
        charges: (0..100)
            .map(|i| if i % 2 == 0 { -1.0 } else { 1.0 })
            .collect(),
        edges: [10.0; 3],
        three: true,
    };
    let sim = ions.simulate("{ method: ewald, cutoff: 4.5, tolerance: 1.0e-7 }");
    assert!((energy(&sim) + 15.430_592_22).abs() < 2e-5);
    let first = forces(&sim)[0];
    for (f, expected) in first
        .iter()
        .zip([-0.317_609_26, 0.189_359_84, 0.767_442_27])
    {
        assert!((f - expected).abs() < 2e-6, "{first:?}");
    }
    let tensor = sim.pressure_tensor().0.map(|p| p * 1000.0);
    let expected = [
        -17.565_115,
        1.610_020,
        0.524_503,
        -4.809_119,
        2.062_728,
        4.135_953,
    ];
    for (w, expected) in tensor.iter().zip(expected) {
        assert!((w - expected).abs() < 2e-4, "{tensor:?}");
    }
}

/// Truncated methods approach the complete sum as the cutoff grows.
#[test]
fn reaction_field_and_damped_shifted_force_converge_to_the_ewald_sum() {
    let ions = Ions::rock_salt(5).disordered(0.1);
    let n = ions.charges.len() as f64;
    let exact = ions.simulate("{ method: ewald, cutoff: 4.5, tolerance: 1.0e-6 }");
    let (energy_0, forces_0) = (energy(&exact), forces(&exact));
    let scale = rms_difference(&forces_0, &vec![[0.0; 3]; forces_0.len()]);
    for method in ["reactionField", "dampedShiftedForce"] {
        let error = |cutoff: f64| {
            let sim = ions.simulate(&format!("{{ method: {method}, cutoff: {cutoff} }}"));
            let error = rms_difference(&forces_0, &forces(&sim)) / scale;
            (error, (energy(&sim) - energy_0).abs() / n)
        };
        let (near, far) = (error(2.4), error(4.9));
        assert!(
            far.0 < 0.6 * near.0 && far.0 < 0.1,
            "{method} {near:?} {far:?}"
        );
        assert!(far.1 < 0.01, "{method} {near:?} {far:?}");
    }
}
