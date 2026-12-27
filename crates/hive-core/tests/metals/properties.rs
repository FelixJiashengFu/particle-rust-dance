//! Published numbers and exact relations. Energies are in units of `epsilon`, lengths in units of
//! `a`, unless a name says otherwise.
use glam::DVec3;
use hive_core::{CpuSimulation, IntegratorMode};

use crate::common::{config, crystal, free_cluster, place, window, Metal, AG, AU, CU, NI};

/// Wide enough for every pair of a small cluster, so that the window plays no role.
const OPEN: [f64; 2] = [5.0, 6.0];
const SHORT: [f64; 2] = [2.1, 2.4];
/// eV per cubic Angstrom in GPa.
const GPA: f64 = 160.217_66;

const TETRAHEDRON: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];

fn octahedron() -> Vec<DVec3> {
    DVec3::AXES.into_iter().flat_map(|a| [a, -a]).collect()
}

/// A central atom and the twelve corners of an icosahedron.
fn icosahedron() -> Vec<DVec3> {
    let golden = 0.5 * (1.0 + 5f64.sqrt());
    let mut x = vec![DVec3::ZERO];
    for a in [1.0, -1.0] {
        for b in [golden, -golden] {
            x.extend([
                DVec3::new(0.0, a, b),
                DVec3::new(a, b, 0.0),
                DVec3::new(b, 0.0, a),
            ]);
        }
    }
    x
}

/// Lowest energy of a shape whose size is the only free length.
fn best_size(metal: &Metal, shape: &[DVec3]) -> f64 {
    let energy = |size: f64| {
        let x: Vec<_> = shape
            .iter()
            .map(|p| DVec3::splat(10.0) + size * *p)
            .collect();
        let sim = free_cluster(&[*metal], &x, &vec![0; x.len()], OPEN);
        f64::from(sim.stats().sum_pe)
    };
    let nearest = shape[1..]
        .iter()
        .map(|p| p.distance(shape[0]))
        .fold(f64::INFINITY, f64::min);
    // Golden-section search between nearest distances of 0.5 a and 0.8 a.
    let (mut low, mut high) = (0.5 / nearest, 0.8 / nearest);
    for _ in 0..40 {
        let step = 0.381_966 * (high - low);
        if energy(low + step) < energy(high - step) {
            high -= step;
        } else {
            low += step;
        }
    }
    energy(0.5 * (low + high))
}

/// Global minima of J. P. K. Doye and D. J. Wales, New J. Chem. 22, 733 (1998), from the tables at
/// https://doye.chem.ox.ac.uk/jon/structures/SC.html, which give four decimals.
#[test]
fn small_clusters_have_the_energies_of_the_cambridge_cluster_database() {
    let triangle = [0.0f64, 120.0, 240.0].map(|deg| {
        let (s, c) = deg.to_radians().sin_cos();
        DVec3::new(c, s, 0.0)
    });
    let shapes = [
        triangle.to_vec(),
        TETRAHEDRON.map(DVec3::from_array).to_vec(),
        octahedron(),
        icosahedron(),
    ];
    for (metal, published) in [
        (AG, [-1704.6905, -2601.8447, -4378.8875, -10968.5082]),
        (NI, [-480.8560, -709.5396, -1163.9640, -2808.5765]),
        (AU, [-633.7771, -904.1153, -1433.8252, -3280.3843]),
    ] {
        for (shape, expected) in shapes.iter().zip(published) {
            let energy = best_size(&metal.reduced(), shape);
            let error: f64 = (energy / expected - 1.0).abs();
            assert!(error < 5e-7, "{} {}: {energy}", metal.name, shape.len());
        }
    }
}

/// The 38-atom octahedron with cut corners relaxes to the published minimum in the engine itself.
#[test]
fn minimization_finds_the_published_energy_of_38_atoms() {
    let mut x = Vec::new();
    for i in -4i32..=4 {
        for j in -4i32..=4 {
            for k in -4i32..=4 {
                // Sites of the fcc lattice around the center of an octahedral hole.
                let inside =
                    i.abs() + j.abs() + k.abs() <= 4 && i.abs().max(j.abs()).max(k.abs()) <= 2;
                if (i + j + k).rem_euclid(2) == 1 && inside {
                    x.push(DVec3::splat(10.0) + 0.49 * DVec3::new(i.into(), j.into(), k.into()));
                }
            }
        }
    }
    assert_eq!(x.len(), 38);
    let start = free_cluster(&[NI.reduced()], &x, &[0; 38], OPEN);
    let mut cfg = start.config().clone();
    cfg.simulation.integrator = IntegratorMode::Minimize;
    cfg.simulation.dt = 1e-4;
    let mut sim = place(&cfg, &x, &[0; 38]);
    sim.step(600);
    let energy = f64::from(sim.stats().sum_pe);
    assert!((energy / -8917.7056 - 1.0).abs() < 3e-7, "{energy}");
}

/// Sums over the fcc lattice in double precision: `(S_n, S_m)` for a window and spacing.
fn lattice_sums(metal: &Metal, spacing: f64, range: [f64; 2]) -> [f64; 2] {
    let reach = (2.0 * range[1] / spacing).ceil() as i32;
    let mut sums = [0.0; 2];
    for i in -reach..=reach {
        for j in -reach..=reach {
            for k in -reach..=reach {
                let r = 0.5 * spacing * f64::from(i * i + j * j + k * k).sqrt();
                if (i + j + k) % 2 == 0 && r > 0.0 && r < range[1] {
                    let s = window(r, range);
                    sums[0] += s * r.powf(-metal.n);
                    sums[1] += s * r.powf(-metal.m);
                }
            }
        }
    }
    sums
}

fn reference_energy(metal: &Metal, spacing: f64, range: [f64; 2]) -> f64 {
    let [repulsion, density] = lattice_sums(metal, spacing, range);
    0.5 * repulsion - metal.c * density.sqrt()
}

/// Sutton and Chen fitted `epsilon` to the cohesive energy and fixed `c` by the condition that the
/// crystal has no pressure at the lattice constant `a`. The published coefficients therefore have
/// to give both back once the range is long enough.
///
/// Cagin et al. (tables II to V) list the potential energy at 300 K in kJ/mol. A classical crystal
/// holds 3/2 kT per atom above its energy at rest, which gives the energies to compare with.
#[test]
fn the_crystals_have_the_published_lattice_constant_and_cohesive_energy() {
    let wide = [3.9, 4.0];
    for (metal, at_300_kelvin) in [
        (NI, -424.518_44),
        (CU, -333.779_63),
        (AG, -281.699_31),
        (AU, -360.794_01),
    ] {
        let sim = CpuSimulation::new(&crystal(&metal, 9, 1.0, wide), 1);
        let per_atom = f64::from(sim.stats().sum_pe) / f64::from(sim.particle_count());
        let exact = metal.epsilon * reference_energy(&metal, 1.0, wide);
        assert!((per_atom / exact - 1.0).abs() < 1e-5, "{per_atom} {exact}");
        let published = (at_300_kelvin - 1.5 * 8.314_463e-3 * 300.0) / 96.485_33;
        let error: f64 = (per_atom / published - 1.0).abs();
        assert!(error < 2e-3, "{}: {per_atom} {published}", metal.name);
        // The pressure left over from the cut tail is a small part of the bulk modulus.
        let pressure = sim.pressure_tensor().0[0] * GPA;
        assert!(pressure.abs() < 0.15, "{}: {pressure} GPa", metal.name);
    }
}

/// Spacing without pressure for a short window.
fn relaxed_spacing(metal: &Metal, range: [f64; 2]) -> f64 {
    let pressure = |spacing: f64| {
        CpuSimulation::new(&crystal(metal, 5, spacing, range), 1)
            .pressure_tensor()
            .0[0]
    };
    let (mut low, mut high) = (0.99, 1.01);
    for _ in 0..14 {
        let middle = 0.5 * (low + high);
        if pressure(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// `[C11, C12, C44]` from the stress of a strained crystal in the unit of pressure of `rule`.
///
/// The tetragonal cell with edges along [110], [-110] and [001] turns a shear of the cubic axes
/// into a stretch of two edges.
fn elastic_constants(rule: &str, reach: f64, spacing: f64) -> [f64; 3] {
    let h = 5e-4;
    let stress = |turned: bool, strain: [f64; 3]| {
        let (repeat, base, sites) = if turned {
            (
                [7, 7, 5],
                [0.5f64.sqrt(), 0.5f64.sqrt(), 1.0],
                "[{ at: [0, 0, 0] }, { at: [0.5, 0.5, 0.5] }]",
            )
        } else {
            (
                [5; 3],
                [1.0; 3],
                "[{ at: [0, 0, 0] }, { at: [0.5, 0.5, 0] }, { at: [0.5, 0, 0.5] }, { at: [0, 0.5, 0.5] }]",
            )
        };
        let edge: [f64; 3] =
            std::array::from_fn(|k| f64::from(repeat[k]) * base[k] * spacing * (1.0 + strain[k]));
        let count = repeat.iter().product::<i32>() * if turned { 2 } else { 4 };
        let cfg = config(&format!(
            "simulation:
  count: {count}
  threeDimensions: true
  boundary: periodic
  size: {{ width: {}, height: {}, depth: {} }}
  minGridSize: {reach}
  initTemperature: 0
  initialCell: {{ repeat: {repeat:?}, sites: {sites} }}
particles:
  M: {{ mass: 1, radius: 0.35 }}
interactions:
{rule}",
            edge[0], edge[1], edge[2]
        ));
        // The stress is minus the pressure.
        CpuSimulation::new(&cfg, 1).pressure_tensor().0.map(|p| -p)
    };
    let stiffness = |turned: bool, response: usize, axis: usize| {
        let strain = |h: f64| {
            let mut e = [0.0; 3];
            e[axis] = h;
            e
        };
        (stress(turned, strain(h))[response] - stress(turned, strain(-h))[response]) / (2.0 * h)
    };
    [
        stiffness(false, 0, 0),
        stiffness(false, 1, 0),
        0.5 * (stiffness(true, 0, 0) - stiffness(true, 1, 0)),
    ]
}

/// The expected values in GPa are second derivatives of the lattice energy without a window, from a
/// separate calculation in double precision with every neighbor up to `24 a`. Cagin et al. give
/// 153, 119 and 49 GPa for copper at 300 K, where a crystal is softer.
#[test]
fn elastic_constants_break_the_cauchy_relation_that_pairs_must_obey() {
    let turn = |metal: &Metal| {
        let spacing = relaxed_spacing(metal, SHORT);
        let rule = format!(
            "  suttonChen:\n{}",
            metal.rule(SHORT).replace(metal.name, "M")
        );
        elastic_constants(&rule, SHORT[1] * metal.a, spacing * metal.a).map(|c| c * GPA)
    };
    for (metal, expected) in [
        (CU, [169.2, 130.0, 58.5]),
        (AG, [140.4, 96.2, 59.2]),
        (AU, [179.9, 147.8, 42.2]),
    ] {
        let [c11, c12, c44] = turn(&metal);
        for (value, expected) in [c11, c12, c44].into_iter().zip(expected) {
            let error: f64 = (value / expected - 1.0).abs();
            assert!(error < 0.03, "{}: {value} and {expected}", metal.name);
        }
        assert!(
            c12 - c44 > 30.0,
            "{}: Cauchy pressure {}",
            metal.name,
            c12 - c44
        );
        // 18 V B / E = n m, equation 9 of Sutton and Chen, here for a finite range.
        let bulk = (c11 + 2.0 * c12) / (3.0 * GPA);
        let volume = 0.25 * (relaxed_spacing(&metal, SHORT) * metal.a).powi(3);
        let energy = -metal.epsilon * reference_energy(&metal, 1.0, SHORT);
        let product = 18.0 * volume * bulk / energy;
        let error = (product / (metal.n * metal.m) - 1.0).abs();
        assert!(error < 0.03, "{}: {product}", metal.name);
    }

    // Force-shifted Lennard-Jones pairs at their own zero-pressure spacing.
    let rule = "  lennardJones:\n    M-M: { sigma: 1, epsilon: 1, shiftedForceCutoff: 2.5 }\n";
    let edge = |spacing: f64| elastic_constants(rule, 2.5, spacing);
    let [c11, c12, c44] = edge(lennard_jones_spacing());
    assert!(c11 > c12 && c12 > 10.0, "{c11} {c12}");
    assert!((c12 / c44 - 1.0).abs() < 2e-3, "C12 {c12} and C44 {c44}");
}

/// Zero of the lattice sum of the force-shifted pair force.
fn lennard_jones_spacing() -> f64 {
    let force = |r: f64| 24.0 * (2.0 * r.powi(-13) - r.powi(-7));
    let pull = |spacing: f64| {
        let mut sum = 0.0;
        for i in -5i32..=5 {
            for j in -5i32..=5 {
                for k in -5i32..=5 {
                    let r = 0.5 * spacing * f64::from(i * i + j * j + k * k).sqrt();
                    if (i + j + k) % 2 == 0 && r > 0.0 && r < 2.5 {
                        sum += r * (force(r) - force(2.5));
                    }
                }
            }
        }
        sum
    };
    let (mut low, mut high) = (1.5, 1.7);
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if pull(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// The bonds that are lost and the bonds that become stronger, in double precision.
fn rigid_vacancy(metal: &Metal, spacing: f64) -> f64 {
    let [repulsion, density] = lattice_sums(metal, spacing, SHORT);
    let mut stronger = 0.0;
    for i in -5i32..=5 {
        for j in -5i32..=5 {
            for k in -5i32..=5 {
                let r = 0.5 * spacing * f64::from(i * i + j * j + k * k).sqrt();
                if (i + j + k) % 2 == 0 && r > 0.0 && r < SHORT[1] {
                    let lost = window(r, SHORT) * r.powf(-metal.m);
                    stronger += density.sqrt() - (density - lost).sqrt();
                }
            }
        }
    }
    metal.c * stronger - 0.5 * repulsion
}

/// Energy to take one atom out of the crystal and put it back on a kink, before and after the
/// neighbors move. Pairs alone would give the cohesive energy itself without relaxation.
#[test]
fn a_vacancy_costs_much_less_than_the_cohesive_energy() {
    for (metal, dt) in [(CU, 8e-5), (AG, 1.5e-5), (AU, 5e-5)] {
        let metal = metal.reduced();
        let spacing = relaxed_spacing(&metal, SHORT);
        let full = CpuSimulation::new(&crystal(&metal, 5, spacing, SHORT), 1);
        let per_atom = f64::from(full.stats().sum_pe) / 500.0;
        let mut sites: Vec<_> = full
            .snapshot()
            .positions
            .iter()
            .map(|p| DVec3::from_array(p.map(f64::from)))
            .collect();
        sites.pop();
        let mut cfg = full.config().clone();
        cfg.simulation.count = 499;
        cfg.simulation.initial_cell = None;
        cfg.simulation.integrator = IntegratorMode::Minimize;
        cfg.simulation.dt = dt;
        let mut sim = place(&cfg, &sites, &[0; 499]);
        let cost = |sim: &CpuSimulation| f64::from(sim.stats().sum_pe) - 499.0 * per_atom;
        let rigid = cost(&sim);
        let expected = rigid_vacancy(&metal, spacing);
        assert!((rigid / expected - 1.0).abs() < 2e-3, "{rigid} {expected}");
        sim.step(80);
        let relaxed = cost(&sim);
        assert!(relaxed > 0.0 && relaxed < rigid, "{relaxed} {rigid}");
        let part = relaxed / -per_atom;
        assert!((0.15..0.6).contains(&part), "{}: {part}", metal.name);
    }
}
