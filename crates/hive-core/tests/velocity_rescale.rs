//! Statistics and energy bookkeeping of the stochastic velocity rescaling of Bussi, Donadio and
//! Parrinello, J. Chem. Phys. 126, 014101 (2007).

use hive_core::dynamics::degrees_of_freedom;
use hive_core::{
    parse_yaml_config, validate_config, BarostatMode, CpuSimulation, ParticleSnapshot,
    SimulationConfig, ThermostatMode, ValidationLevel,
};

const FLUID: &str = r"
simulation:
  count: 125
  initialLattice: true
  initTemperature: 1.0
  dT: 0.004
  size: { width: 5.6, height: 5.6, depth: 5.6 }
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: velocityRescale
  thermostatTau: 0.2
  targetVelocity: 3.0
  targetVelocityStrength: 5.0
  minGridSize: 2.5
  maxVelocity: 100
particles:
  A: { mass: 1.0, distribution: 1 }
  B: { mass: 5.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    B-B: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
";

const GAS: &str = r"
simulation:
  count: 8
  initTemperature: 0.3
  dT: 0.02
  size: { width: 6, height: 6, depth: 6 }
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: velocityRescale
  thermostatTau: 0.1
  targetVelocity: 4.5
  minGridSize: 2
  maxVelocity: 100
particles:
  A: { mass: 1.0, distribution: 1 }
";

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

/// Small systems run faster without other threads.
fn alone<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.expect("thread pool").install(work)
}

/// Kinetic energy of every species.
fn kinetic(frame: &ParticleSnapshot) -> [f64; 2] {
    let mut sums = [0.0; 2];
    for (v, &kind) in frame.velocities.iter().zip(&frame.types) {
        let mass = f64::from(frame.species_masses[kind as usize]);
        let square: f64 = v.iter().map(|&c| f64::from(c).powi(2)).sum();
        sums[kind as usize] += 0.5 * mass * square;
    }
    sums
}

fn momentum(frame: &ParticleSnapshot) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for (v, &kind) in frame.velocities.iter().zip(&frame.types) {
        for (total, &c) in sum.iter_mut().zip(v) {
            *total += f64::from(frame.species_masses[kind as usize]) * f64::from(c);
        }
    }
    sum
}

/// `K` has the density of a gamma distribution with `N_f/2` degrees, and its correlation decays
/// by `exp(−Δt/τ)` per step, exactly and for any time step.
#[test]
fn an_ideal_gas_has_the_canonical_kinetic_energy_and_its_correlation() {
    alone(|| {
        let cfg = config(GAS, |_| {});
        let (kt, dof) = (1.5, degrees_of_freedom(&cfg, 8));
        assert_eq!(dof, 21.0);
        let mut sim = CpuSimulation::new(&cfg, 4);
        sim.step(100);
        let steps = 60_000;
        let mean = 0.5 * dof * kt;
        let mut lagged = [0.0; 6];
        let (mut sum, mut squares, mut products) = (0.0, 0.0, [0.0; 6]);
        for step in 0..steps {
            sim.step(1);
            let x = f64::from(sim.stats().sum_ke) - mean;
            (sum, squares) = (sum + x, squares + x * x);
            lagged.rotate_right(1);
            lagged[0] = x;
            if step >= 5 {
                for (product, y) in products.iter_mut().zip(lagged) {
                    *product += x * y;
                }
            }
        }
        let n = f64::from(steps);
        let variance = 0.5 * dof * kt * kt;
        // One value in `2τ/Δt` steps is independent of the last.
        let error = (variance * 10.0 / n).sqrt();
        assert!((sum / n).abs() < 4.0 * error, "mean off by {}", sum / n);
        let ratio = squares / n / variance;
        assert!((ratio - 1.0).abs() < 0.07, "variance ratio {ratio}");
        for (lag, product) in products.iter().enumerate() {
            let expected = (-0.2 * lag as f64).exp();
            let found = product / squares;
            assert!(
                (found - expected).abs() < 0.03,
                "lag {lag}: {found} {expected}"
            );
        }
        assert!(momentum(&sim.snapshot()).iter().all(|p| p.abs() < 1e-3));
    });
}

/// The volume then follows `V^N·exp(−PV/kT)`, as with particles that also exchange momentum.
#[test]
fn an_ideal_gas_at_constant_pressure_has_the_exact_volume_distribution() {
    alone(|| {
        let cfg = config(GAS, |c| {
            let s = &mut c.simulation;
            s.barostat = BarostatMode::CellRescale;
            s.barostat_every = 2;
            s.barostat_tau = 0.3;
            s.compressibility = 1.25;
            s.target_pressure = 0.4;
        });
        let mut sim = CpuSimulation::new(&cfg, 11);
        sim.step(500);
        let samples = 20_000;
        let (mut sum, mut square) = (0.0, 0.0);
        for _ in 0..samples {
            sim.step(2);
            let volume = f64::from(sim.config().simulation.size.volume(true));
            (sum, square) = (sum + volume, square + volume * volume);
        }
        let unit = 1.5 / 0.4;
        let mean = sum / f64::from(samples) / unit;
        let variance = square / f64::from(samples) / (unit * unit) - mean * mean;
        assert!((mean / 9.0 - 1.0).abs() < 0.03, "mean {mean} instead of 9");
        assert!((variance / 9.0 - 1.0).abs() < 0.12, "variance {variance}");
    });
}

/// Force and Laplacian sums of the shifted-force Lennard-Jones fluid, in double precision. Their
/// ratio is the temperature of the positions (Butler et al., J. Chem. Phys. 109, 6519 (1998),
/// doi:10.1063/1.477301).
fn force_and_laplacian(frame: &ParticleSnapshot) -> [f64; 2] {
    let n = frame.positions.len();
    let edge = f64::from(frame.box_size[0]);
    let slope = |r: f64| -48.0 * r.powi(-13) + 24.0 * r.powi(-7);
    let at_cutoff = slope(2.5);
    let mut forces = vec![[0.0f64; 3]; n];
    let mut laplacian = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            let mut dr = [0.0; 3];
            for (k, d) in dr.iter_mut().enumerate() {
                *d = f64::from(frame.positions[i][k]) - f64::from(frame.positions[j][k]);
                *d -= (*d / edge).round() * edge;
            }
            let r = dr.iter().map(|d| d * d).sum::<f64>().sqrt();
            if r >= 2.5 {
                continue;
            }
            let first = slope(r) - at_cutoff;
            let second = 624.0 * r.powi(-14) - 168.0 * r.powi(-8);
            laplacian += 2.0 * (second + 2.0 * first / r);
            for (k, d) in dr.iter().enumerate() {
                forces[i][k] -= first * d / r;
                forces[j][k] += first * d / r;
            }
        }
    }
    let squares = forces.iter().flatten().map(|f| f * f).sum();
    [squares, laplacian]
}

#[test]
fn velocities_and_positions_of_a_fluid_have_the_target_temperature() {
    alone(|| {
        let cfg = config(FLUID, |c| {
            c.particles[1].def.mass = 1.0;
            c.simulation.thermostat_tau = 0.05;
        });
        let dof = degrees_of_freedom(&cfg, 125);
        let mut sim = CpuSimulation::new(&cfg, 21);
        sim.step(1_000);
        let (mut energy, mut squares, mut laplacian) = (0.0, 0.0, 0.0);
        let samples = 300;
        for _ in 0..samples {
            sim.step(15);
            let frame = sim.snapshot();
            energy += kinetic(&frame).iter().sum::<f64>();
            let [f, l] = force_and_laplacian(&frame);
            (squares, laplacian) = (squares + f, laplacian + l);
        }
        let kinetic_t = 2.0 * energy / f64::from(samples) / dof;
        let configurational_t = squares / laplacian;
        assert!((kinetic_t - 1.0).abs() < 0.02, "kinetic {kinetic_t}");
        assert!(
            (configurational_t - 1.0).abs() < 0.03,
            "configurational {configurational_t}"
        );
    });
}

/// Mean kinetic energy per species in units of its share of the canonical value. A species with
/// the mass `m` of the total `M` keeps `(d/2)kT·(1 − m/M)` per particle.
fn equipartition(thermostat: ThermostatMode) -> [f64; 2] {
    alone(|| {
        let cfg = config(FLUID, |c| c.simulation.thermostat = thermostat);
        let mut sim = CpuSimulation::new(&cfg, 8);
        sim.step(1_500);
        let mut sums = [0.0; 2];
        let samples = 200;
        for _ in 0..samples {
            sim.step(15);
            let now = kinetic(&sim.snapshot());
            sums = [sums[0] + now[0], sums[1] + now[1]];
        }
        let frame = sim.snapshot();
        let mass_of = |kind: usize| f64::from(frame.species_masses[kind]);
        let total: f64 = frame.types.iter().map(|&t| mass_of(t as usize)).sum();
        [0, 1].map(|kind| {
            let count = frame.types.iter().filter(|&&t| t as usize == kind).count() as f64;
            sums[kind] / f64::from(samples) / (1.5 * count * (1.0 - mass_of(kind) / total))
        })
    })
}

#[test]
fn light_and_heavy_particles_share_the_target_temperature() {
    let [light, heavy] = equipartition(ThermostatMode::VelocityRescale);
    assert!((light - 1.0).abs() < 0.04, "light {light}");
    assert!((heavy - 1.0).abs() < 0.04, "heavy {heavy}");
    // The Berendsen scaling of this program aims at the plain mean of v², which a mixture of
    // masses 1 and 5 reaches at the temperature 1/<1/m> = 1.67.
    let [light, heavy] = equipartition(ThermostatMode::Berendsen);
    for ratio in [light, heavy] {
        assert!((ratio - 1.0 / 0.6).abs() < 0.12, "Berendsen {ratio}");
    }
}

/// Root mean square change of the effective energy per particle over one unit of time.
fn energy_error(dt: f32) -> f64 {
    let cfg = config(FLUID, |c| c.simulation.dt = dt);
    let mut warm = CpuSimulation::new(&config(FLUID, |_| {}), 3);
    warm.step(500);
    let mut sim = CpuSimulation::from_snapshot(&cfg, &warm.snapshot(), 3).expect("frame");
    let start = sim.conserved_energy().expect("booked");
    let steps = (1.0 / dt).round() as u32;
    let (mut sum, mut exchanged) = (0.0, 0.0f64);
    for _ in 0..steps {
        sim.step(1);
        sum += (sim.conserved_energy().expect("booked") - start).powi(2);
        exchanged = exchanged.max(sim.energy_exchange().expect("booked").total().abs());
    }
    let error = (sum / f64::from(steps)).sqrt();
    assert!(exchanged > 20.0 * error, "{exchanged} {error}");
    error / 125.0
}

#[test]
fn the_effective_energy_drifts_with_the_square_of_the_time_step() {
    alone(|| {
        let [coarse, middle, fine] = [0.008, 0.004, 0.002].map(energy_error);
        assert!(fine < 1e-3, "{fine}");
        let slopes = [coarse / middle, middle / fine].map(f64::log2);
        for slope in slopes {
            assert!((1.4..2.6).contains(&slope), "{coarse} {middle} {fine}");
        }
    });
}

#[test]
fn volume_moves_are_part_of_the_effective_energy() {
    let cfg = config(FLUID, |c| {
        let s = &mut c.simulation;
        s.barostat = BarostatMode::CellRescale;
        s.target_pressure = 1.0;
        s.dt = 0.002;
    });
    let mut sim = CpuSimulation::new(&cfg, 5);
    sim.step(200);
    let before = sim.conserved_energy().expect("booked");
    sim.step(500);
    let change = (sim.conserved_energy().expect("booked") - before) / 125.0;
    let work = sim.energy_exchange().expect("booked").volume_moves / 125.0;
    assert!(change.abs() < 3e-3, "{change}");
    assert!(work.abs() > 10.0 * change.abs(), "{work} {change}");
}

#[test]
fn removing_the_drift_stops_the_centre_of_mass_and_is_booked() {
    let moving = |edit: fn(&mut SimulationConfig)| {
        let cfg = config(FLUID, edit);
        let mut frame = CpuSimulation::new(&cfg, 2).snapshot();
        for v in &mut frame.velocities {
            v[0] += 0.5;
        }
        CpuSimulation::from_snapshot(&cfg, &frame, 2).expect("frame")
    };
    let mut kept = moving(|c| c.simulation.thermostat = ThermostatMode::None);
    kept.step(20);
    let mass: f64 = kept
        .snapshot()
        .types
        .iter()
        .map(|&t| [1.0, 5.0][t as usize])
        .sum();
    assert!((momentum(&kept.snapshot())[0] / mass - 0.5).abs() < 1e-3);
    assert_eq!(kept.conserved_energy(), None);

    for thermostat in [ThermostatMode::None, ThermostatMode::VelocityRescale] {
        let mut sim = if thermostat == ThermostatMode::None {
            moving(|c| {
                c.simulation.thermostat = ThermostatMode::None;
                c.simulation.remove_drift = 10;
            })
        } else {
            moving(|c| c.simulation.remove_drift = 10)
        };
        let start = sim.conserved_energy().expect("booked");
        sim.step(9);
        assert!(momentum(&sim.snapshot())[0] / mass > 0.3);
        sim.step(1);
        for p in momentum(&sim.snapshot()) {
            assert!((p / mass).abs() < 1e-6, "{p}");
        }
        let exchange = sim.energy_exchange().expect("booked");
        let removed = exchange.drift_removal.value() / (-0.125 * mass);
        // The thermostat has slowed the drift down a little by then.
        assert!((0.5..1.01).contains(&removed), "{removed}");
        let end = sim.conserved_energy().expect("booked");
        assert!((end - start).abs() / 125.0 < 5e-3, "{start} {end}");
    }
}

#[test]
fn a_run_repeats_for_any_number_of_threads_and_differs_between_seeds() {
    let cfg = config(FLUID, |c| {
        c.simulation.count = 1_000;
        c.simulation.size = [11.2; 3].into();
    });
    let state = |threads, seed| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.expect("thread pool").install(|| {
            let mut sim = CpuSimulation::new(&cfg, seed);
            sim.step(40);
            sim.engine_state().to_bytes()
        })
    };
    let one = state(1, 6);
    assert!(one == state(3, 6) && one == state(8, 6));
    assert!(one != state(3, 7));
}

#[test]
fn unsuitable_settings_are_refused_and_the_rest_is_kept_in_files() {
    let count = |edit: &dyn Fn(&mut SimulationConfig), level| {
        let mut cfg = parse_yaml_config(FLUID).expect("yaml");
        edit(&mut cfg);
        let messages = validate_config(&cfg).into_iter();
        messages.filter(|m| m.level == level).count()
    };
    use ValidationLevel::{Error, Warning};
    assert_eq!(count(&|_| {}, Error), 0);
    let warnings = count(&|_| {}, Warning);
    let bad: [&dyn Fn(&mut SimulationConfig); 5] = [
        &|c| c.simulation.thermostat_tau = 0.0,
        &|c| c.simulation.thermostat_tau = f32::NAN,
        &|c| {
            c.simulation.remove_drift = 10;
            c.simulation.boundary = hive_core::BoundaryMode::Reflect;
        },
        &|c| {
            c.simulation.remove_drift = 10;
            c.simulation.integrator = hive_core::IntegratorMode::Langevin;
        },
        &|c| {
            c.simulation.remove_drift = 10;
            c.simulation.thermostat = ThermostatMode::Langevin;
        },
    ];
    for edit in bad {
        assert_eq!(count(edit, Error), 1);
    }
    let cold = |c: &mut SimulationConfig| c.simulation.target_velocity = 0.0;
    assert_eq!(count(&cold, Warning), warnings + 1);
    // Unlike the older global thermostats this one is canonical and suits the barostat.
    let pressure = |thermostat| {
        move |c: &mut SimulationConfig| {
            c.simulation.barostat = BarostatMode::CellRescale;
            c.simulation.target_pressure = 1.0;
            c.simulation.thermostat = thermostat;
        }
    };
    assert_eq!(
        count(&pressure(ThermostatMode::VelocityRescale), Warning),
        warnings
    );
    assert_eq!(
        count(&pressure(ThermostatMode::NoseHoover), Warning),
        warnings + 1
    );

    let cfg = config(FLUID, |c| {
        c.simulation.thermostat_tau = 0.7;
        c.simulation.remove_drift = 200;
    });
    let text = hive_core::serialize_yaml_config(&cfg).expect("yaml");
    let read = parse_yaml_config(&text).expect("yaml").simulation;
    assert_eq!((read.thermostat_tau, read.remove_drift), (0.7, 200));
    assert_eq!(read.thermostat, ThermostatMode::VelocityRescale);
    for name in ["bussi", "csvr", "v-rescale", "velocity_rescale"] {
        let yaml = FLUID.replace(
            "thermostat: velocityRescale",
            &format!("thermostat: {name}"),
        );
        let mode = parse_yaml_config(&yaml).expect(name).simulation.thermostat;
        assert_eq!(mode, ThermostatMode::VelocityRescale);
    }
    let plain = FLUID
        .replace("  thermostatTau: 0.2\n", "")
        .replace("velocityRescale", "none");
    let plain = hive_core::serialize_yaml_config(&parse_yaml_config(&plain).unwrap()).unwrap();
    for key in ["thermostat_tau", "remove_drift", "force_tolerance"] {
        assert!(!plain.contains(key), "{key}");
    }
}

/// The first forces of a relaxed frame give the particles only about 1e-15 to 1e-9 of energy each.
#[test]
fn heating_from_rest_gives_the_same_energy_with_a_neighbor_list() {
    let first_steps = |skin: f32| {
        let cfg = config(FLUID, |c| {
            c.simulation.neighbor_skin = skin;
            c.simulation.init_temperature = Some(0.0);
        });
        let mut sim = CpuSimulation::new(&cfg, 5);
        let start = sim.conserved_energy().expect("booked");
        sim.step(4);
        let change = sim.conserved_energy().expect("booked") - start;
        (kinetic(&sim.snapshot())[0], change)
    };
    let (expected, drift) = first_steps(0.0);
    assert!(expected > 0.1 && drift.abs() < 0.01, "{expected} {drift}");
    let (listed, drift) = first_steps(0.2);
    assert!(drift.abs() < 0.01, "{drift}");
    assert!(
        (listed / expected - 1.0).abs() < 0.01,
        "{listed} {expected}"
    );
}
