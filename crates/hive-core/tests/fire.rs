//! Energy minimization with FIRE 2.0 (Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020)).

use hive_core::{
    parse_yaml_config, validate_config, CellSite, CpuSimulation, InitialCell, IntegratorMode,
    ParticleSnapshot, RuntimeOverrides, SimulationConfig, ValidationLevel,
};

const LJ: &str = r"
simulation:
  count: 256
  dT: 0.005
  size: { width: 6.2, height: 6.2, depth: 6.2 }
  threeDimensions: true
  boundary: periodic
  integrator: fire
  thermostat: none
  initTemperature: 0
  minGridSize: 2.5
  forceTolerance: 0.002
particles:
  Ar: { mass: 1.0 }
interactions:
  lennardJones:
    Ar-Ar: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
";

/// Stillinger and Weber, Phys. Rev. B 31, 5262 (1985), in units of ε and σ.
const SILICON: &str = r"
simulation:
  count: 216
  dT: 0.005
  size: { width: 7.777, height: 7.777, depth: 7.777 }
  threeDimensions: true
  boundary: periodic
  integrator: fire
  thermostat: none
  initTemperature: 0
  minGridSize: 1.85
  forceTolerance: 0.002
particles:
  Si: { mass: 1.0 }
interactions:
  stillinger_weber:
    Si-Si-Si: { epsilon: 1.0, sigma: 1.0, a: 1.8, A: 7.049556277, B: 0.6022245584, p: 4, q: 0, lambda: 21, gamma: 1.2, cosTheta0: -0.3333333333 }
";

const FCC: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.0],
];

fn config(yaml: &str, edit: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(yaml).expect("yaml");
    edit(&mut cfg);
    let errors: Vec<_> = validate_config(&cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    cfg
}

fn lattice(species: &str, sites: &[[f32; 3]], repeat: u32) -> Option<InitialCell> {
    let sites = sites.iter().map(|&at| CellSite {
        species: Some(species.into()),
        at,
    });
    Some(InitialCell {
        repeat: [repeat; 3],
        sites: sites.collect(),
    })
}

/// Even noise in `0..1` from integers, which gives the same values on every platform.
fn noise(n: usize) -> f32 {
    let n = (n as u32).wrapping_add(1).wrapping_mul(0x9E37_79B9);
    let n = (n ^ (n >> 15)).wrapping_mul(0x85EB_CA6B);
    ((n ^ (n >> 13)) >> 8) as f32 / 16_777_216.0
}

/// Moves every particle by up to `reach` along each axis.
fn displace(frame: &mut ParticleSnapshot, reach: f32) {
    let edge = frame.box_size[0];
    for (i, p) in frame.positions.iter_mut().enumerate() {
        for (k, x) in p.iter_mut().enumerate() {
            *x = (*x + 2.0 * reach * (noise(i * 3 + k) - 0.5)).rem_euclid(edge);
        }
    }
    frame.unwrapped_positions.clone_from(&frame.positions);
}

fn perturbed_crystal(cfg: &SimulationConfig) -> CpuSimulation {
    let mut frame = CpuSimulation::new(cfg, 1).snapshot();
    displace(&mut frame, 0.08);
    CpuSimulation::from_snapshot(cfg, &frame, 1).expect("frame")
}

fn energy(sim: &CpuSimulation) -> f64 {
    let frame = sim.snapshot();
    let sum: f64 = frame.potential_energies.iter().map(|&e| f64::from(e)).sum();
    sum / frame.positions.len() as f64
}

fn largest_force(sim: &CpuSimulation) -> f64 {
    let square = |f: &[f32; 3]| f.iter().map(|&c| f64::from(c).powi(2)).sum::<f64>();
    sim.snapshot()
        .forces
        .iter()
        .map(square)
        .fold(0.0, f64::max)
        .sqrt()
}

/// Force evaluations until the largest force is not above `limit`, counted in the same way for
/// every integrator.
fn evaluations(mut sim: CpuSimulation, limit: f64, at_most: u32) -> Option<u32> {
    for done in 1..=at_most {
        if largest_force(&sim) <= limit {
            return Some(done);
        }
        sim.step(1);
    }
    None
}

/// Energy per particle of the perfect lattice from a direct sum in double precision.
fn lattice_energy(edge: f64, cells: i32) -> f64 {
    let a = edge / f64::from(cells);
    let phi = |r: f64| 4.0 * (r.powi(-12) - r.powi(-6));
    let slope = -48.0 * 2.5f64.powi(-13) + 24.0 * 2.5f64.powi(-7);
    let mut sum = 0.0;
    for [x, y, z] in
        (-3i32..=3).flat_map(|x| (-3i32..=3).flat_map(move |y| (-3i32..=3).map(move |z| [x, y, z])))
    {
        for site in FCC {
            let r = [x, y, z]
                .iter()
                .zip(site)
                .map(|(&n, s)| (a * (f64::from(n) + f64::from(s))).powi(2))
                .sum::<f64>()
                .sqrt();
            if r > 0.0 && r < 2.5 {
                sum += 0.5 * (phi(r) - phi(2.5) - (r - 2.5) * slope);
            }
        }
    }
    sum
}

fn crystal() -> SimulationConfig {
    config(LJ, |c| c.simulation.initial_cell = lattice("Ar", &FCC, 4))
}

#[test]
fn a_perturbed_crystal_returns_to_the_energy_of_the_lattice() {
    let cfg = crystal();
    let exact = lattice_energy(6.2, 4);
    let mut sim = perturbed_crystal(&cfg);
    let start = energy(&sim);
    assert!(start > exact + 0.1, "{start} {exact}");
    sim.step(400);
    let report = sim.minimization().expect("a minimization");
    assert!(report.converged && report.max_force <= 0.002, "{report:?}");
    assert!(report.force_evaluations < 150, "{report:?}");
    assert!((largest_force(&sim) - report.max_force).abs() < 1e-9);
    assert!((energy(&sim) - exact).abs() < 2e-6 * exact.abs(), "{exact}");
}

#[test]
fn the_configuration_stays_as_it_is_after_convergence() {
    let mut sim = perturbed_crystal(&crystal());
    sim.step(400);
    let before = sim.engine_state();
    assert_eq!(sim.stats().sum_ke, 0.0);
    sim.step(50);
    let after = sim.engine_state();
    assert_eq!(after.step, before.step + 50);
    assert_eq!(after.dynamics, before.dynamics);
    let bytes = |state: &hive_core::EngineState| {
        let particles: &[u8] = bytemuck::cast_slice(&state.particles);
        particles.to_vec()
    };
    assert!(bytes(&after) == bytes(&before));

    // Another model starts a new search, which also ends.
    let mut overrides = RuntimeOverrides::default();
    overrides.set_param("interactions.lennard_jones.Ar-Ar.epsilon", 1.5);
    overrides.set_param("simulation.forceTolerance", 0.01);
    sim.update_overrides(&overrides).expect("overrides");
    assert!(!sim.engine_state().dynamics.fire.at_rest());
    sim.step(100);
    assert!(sim.minimization().expect("a minimization").converged);
}

/// Atoms at random in the box at the density of the liquid.
fn quench(integrator: IntegratorMode) -> CpuSimulation {
    let cfg = config(LJ, |c| {
        let s = &mut c.simulation;
        s.count = 108;
        s.size = [5.2; 3].into();
        s.initial_core_scale = Some(0.75);
        s.integrator = integrator;
    });
    CpuSimulation::new(&cfg, 12)
}

#[test]
fn a_quenched_liquid_needs_far_fewer_evaluations_than_steepest_descent() {
    let start = energy(&quench(IntegratorMode::Fire));
    let fire = evaluations(quench(IntegratorMode::Fire), 0.05, 3_000).expect("fire converges");
    assert!(
        evaluations(quench(IntegratorMode::Minimize), 0.05, 3 * fire).is_none(),
        "steepest descent is less than three times slower than {fire}"
    );
    let mut sim = quench(IntegratorMode::Fire);
    let mut last = start;
    for _ in 0..10 {
        sim.step(150);
        let now = energy(&sim);
        assert!(now < last + 1e-3, "{last} {now}");
        last = now;
    }
    assert!(last < start - 1.0);
}

/// Three missing atoms. Their neighbors feel no force in the ideal lattice, because the bonds
/// that are left keep their ideal lengths and angles. Displacements start the relaxation.
fn diamond_with_vacancies(integrator: IntegratorMode) -> CpuSimulation {
    let mut sites: Vec<[f32; 3]> = FCC.to_vec();
    sites.extend(FCC.map(|s| s.map(|x| x + 0.25)));
    let cfg = config(SILICON, |c| {
        c.simulation.initial_cell = lattice("Si", &sites, 3);
        c.simulation.integrator = integrator;
    });
    let frame = CpuSimulation::new(&cfg, 1).snapshot();
    let kept: Vec<usize> = (0..frame.positions.len())
        .filter(|i| ![0, 101, 180].contains(i))
        .collect();
    let mut frame = frame.filter_by_indices(&kept);
    displace(&mut frame, 0.05);
    let mut cfg = cfg;
    cfg.simulation.initial_cell = None;
    cfg.simulation.count = kept.len() as u32;
    CpuSimulation::from_snapshot(&cfg, &frame, 1).expect("frame")
}

#[test]
fn silicon_relaxes_around_vacancies() {
    let mut sim = diamond_with_vacancies(IntegratorMode::Fire);
    let start = energy(&sim);
    let fire = evaluations(diamond_with_vacancies(IntegratorMode::Fire), 0.002, 2_000);
    let fire = fire.expect("fire converges");
    let descent = evaluations(
        diamond_with_vacancies(IntegratorMode::Minimize),
        0.002,
        2 * fire,
    );
    assert!(descent.is_none(), "{fire} {descent:?}");
    sim.step(fire + 5);
    let report = sim.minimization().expect("a minimization");
    assert!(report.converged, "{report:?}");
    assert_eq!(report.force_evaluations, u64::from(fire));
    assert!(energy(&sim) < start);
}

#[test]
fn the_search_does_not_depend_on_threads_or_on_the_neighbor_list() {
    let state = |skin: f32, threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.expect("thread pool").install(|| {
            let mut cfg = crystal();
            cfg.simulation.neighbor_skin = skin;
            let mut sim = perturbed_crystal(&cfg);
            sim.step(60);
            sim.engine_state().to_bytes()
        })
    };
    let listed = state(1e-4, 4);
    assert!(state(0.1, 1) == listed && state(0.4, 3) == listed);
    assert!(state(0.0, 1) == state(0.0, 5));
}

/// Particles that start on top of each other move by a limited distance per step.
#[test]
fn overlapping_particles_are_pulled_apart_in_small_steps() {
    let cfg = config(LJ, |c| {
        c.simulation.count = 200;
        c.simulation.force_tolerance = None;
    });
    let mut sim = CpuSimulation::new(&cfg, 3);
    let limit = 20.0 * 0.005 * 1.001;
    for _ in 0..200 {
        let before = sim.engine_state();
        sim.step(1);
        let after = sim.engine_state();
        let place = |state: &hive_core::EngineState| {
            let mut all: Vec<_> = state.particles.iter().zip(&state.aux).collect::<Vec<_>>();
            all.sort_by_key(|(p, _)| p.orig_id());
            all.iter()
                .map(|(_, a)| a.unwrapped_local)
                .collect::<Vec<_>>()
        };
        for (a, b) in place(&before).iter().zip(place(&after)) {
            let step: f32 = (0..3).map(|k| (b[k] - a[k]).powi(2)).sum();
            // An uphill step is taken back by half in the same move.
            assert!(step.sqrt() <= 1.5 * limit, "{}", step.sqrt());
        }
    }
    assert!(energy(&sim) < 0.0 && energy(&sim).is_finite());
}

#[test]
fn unsuitable_settings_are_refused() {
    let messages = |yaml: &str, level| {
        let cfg = parse_yaml_config(yaml).expect("yaml");
        let all = validate_config(&cfg).into_iter();
        all.filter(|m| m.level == level).count()
    };
    use ValidationLevel::{Error, Warning};
    assert_eq!(messages(LJ, Error), 0);
    let warnings = messages(LJ, Warning);
    for (from, to) in [
        ("forceTolerance: 0.002", "forceTolerance: 0"),
        ("forceTolerance: 0.002", "forceTolerance: .nan"),
        (
            "mass: 1.0 }",
            "mass: 1.0, convertTo: { type: Ar, chance: 1 } }",
        ),
        ("interactions:", "interactions:\n  magneticField: { bz: 1 }"),
        (
            "thermostat: none",
            "thermostat: none\n  barostat: cellRescale\n  targetPressure: 1",
        ),
    ] {
        assert!(LJ.contains(from));
        assert!(messages(&LJ.replace(from, to), Error) >= 1, "{to}");
    }
    let unused = LJ.replace("integrator: fire", "integrator: minimize");
    assert_eq!(messages(&unused, Warning), warnings + 1);
}

#[test]
fn the_examples_are_valid_and_the_quench_converges() {
    let rescaling = include_str!("../../../tools/examples/velocity-rescale.yml");
    let quench = include_str!("../../../tools/examples/fire-quench.yml");
    for yaml in [rescaling, quench] {
        let cfg = parse_yaml_config(yaml).expect("example");
        assert_eq!(validate_config(&cfg), [], "{}", cfg.name);
    }
    let mut sim = CpuSimulation::new(&parse_yaml_config(quench).unwrap(), 42);
    sim.step(5_000);
    let report = sim.minimization().expect("a minimization");
    assert!(report.converged, "{report:?}");
}
