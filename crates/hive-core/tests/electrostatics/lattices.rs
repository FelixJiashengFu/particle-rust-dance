//! Lattice sums with known values.

use crate::common::{energy, forces, Ions};

/// `sum_virial` is the trace of `Σ r⊗f`, which equals the energy for a pure `1/r` interaction.
fn madelung(ions: &Ions, settings: &str, expected: f64, tolerance: f64) {
    let sim = ions.simulate(settings);
    let n = ions.charges.len() as f64;
    let energy = -2.0 * energy(&sim) / n;
    let virial = -2.0 * f64::from(sim.stats().sum_virial) / n;
    assert!(
        (energy - expected).abs() < tolerance && (virial - expected).abs() < 4.0 * tolerance,
        "expected {expected}, energy {energy}, virial {virial}"
    );
    let largest = forces(&sim)
        .into_iter()
        .flatten()
        .fold(0.0, |a: f64, f| a.max(f.abs()));
    assert!(largest < 2e-5, "a force of {largest} on an ideal lattice");
}

#[test]
fn ionic_crystals_have_their_madelung_constants() {
    let settings = "{ method: ewald, cutoff: 2.9, tolerance: 1.0e-8 }";
    // OEIS A085469, A181152 and A182566, for the distance between nearest neighbors.
    madelung(&Ions::rock_salt(3), settings, 1.747_564_594_633, 2e-6);
    let cesium_chloride = [([0.0; 3], 1.0), ([0.5; 3], -1.0)];
    let cell = 2.0 / 3f64.sqrt();
    let ions = Ions::crystal(&cesium_chloride, cell, 6, true);
    madelung(&ions, settings, 1.762_674_773_071, 2e-6);
    let mut zinc_blende = Vec::new();
    for corner in [[0.0; 3], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]] {
        zinc_blende.push((corner, 1.0));
        zinc_blende.push((corner.map(|x| x + 0.25), -1.0));
    }
    let ions = Ions::crystal(&zinc_blende, 4.0 / 3f64.sqrt(), 3, true);
    madelung(&ions, settings, 1.638_055_053_389, 2e-6);
}

#[test]
fn a_checkerboard_of_ions_in_a_plane_has_its_madelung_constant() {
    // The alternating sum of 1/r over a square lattice: Borwein, Borwein and Taylor,
    // J. Math. Phys. 26, 2999 (1985), https://doi.org/10.1063/1.526675.
    let settings = "{ method: ewald, cutoff: 3.9, tolerance: 1.0e-8 }";
    madelung(&Ions::checkerboard(4), settings, 1.615_542_626_713, 2e-6);
}
