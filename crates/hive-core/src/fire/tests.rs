use super::*;

/// Runs the search for one particle in `d` dimensions with the given gradient, exactly as an
/// engine does, and returns the state, the position and the number of force evaluations.
fn search(
    gradient: impl Fn([f64; 2]) -> [f64; 2],
    start: [f64; 2],
    settings: FireSettings,
    limit: u32,
) -> (FireState, [f64; 2]) {
    let (mut x, mut v, mut state) = (start, [0.0; 2], FireState::default());
    let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
    for _ in 0..limit {
        let f = gradient(x).map(|g| -g);
        let totals = Totals {
            power: dot(f, v),
            force_sq: dot(f, f),
            speed_sq: dot(v, v),
            max_force_sq: dot(f, f),
        };
        let step = state.advance(&totals, &settings);
        if state.at_rest() {
            break;
        }
        for k in 0..2 {
            x[k] -= f64::from(step.back) * v[k];
            v[k] = f64::from(step.keep) * v[k] + f64::from(step.push) * f[k];
            x[k] += f64::from(step.dt) * v[k];
        }
    }
    (state, x)
}

fn settings(tolerance: f32) -> FireSettings {
    FireSettings {
        dt: 0.05,
        max_step: 0.1,
        tolerance,
    }
}

/// The single reduction replaces the sums over the pushed velocities.
#[test]
fn the_push_mixes_the_velocity_with_the_direction_of_the_force() {
    let (v, f) = ([0.3, -0.2, 0.5, 0.1], [0.7, 0.4, 0.9, -0.3]);
    let sum = |a: [f64; 4], b: [f64; 4]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let totals = Totals {
        power: sum(f, v),
        force_sq: sum(f, f),
        speed_sq: sum(v, v),
        max_force_sq: 0.9 * 0.9,
    };
    let mut state = FireState {
        dt: 0.05,
        alpha: ALPHA_START,
        status: SEARCHING,
        evaluations: 40,
        ..FireState::default()
    };
    let step = state.advance(&totals, &settings(1e-3));
    let (dt, alpha) = (0.05, 0.25);
    let pushed: Vec<f64> = v.iter().zip(f).map(|(v, f)| v + dt * f).collect();
    let speed = pushed.iter().map(|v| v * v).sum::<f64>().sqrt();
    let force = totals.force_sq.sqrt();
    for ((&v, f), pushed) in v.iter().zip(f).zip(pushed) {
        let direct = (1.0 - alpha) * pushed + alpha * f * speed / force;
        let ours = f64::from(step.keep) * v + f64::from(step.push) * f;
        assert!((ours - direct).abs() < 1e-7, "{ours} {direct}");
    }
    assert_eq!((step.dt, step.back), (0.05, 0.0));
}

#[test]
fn an_uphill_step_is_taken_back_by_half_and_shortens_the_time_step() {
    let mut state = FireState {
        dt: 0.2,
        alpha: 0.1,
        status: SEARCHING,
        evaluations: 40,
        downhill: 30,
        ..FireState::default()
    };
    let uphill = Totals {
        power: -1.0,
        force_sq: 4.0,
        speed_sq: 1.0,
        max_force_sq: 4.0,
    };
    let step = state.advance(&uphill, &settings(1e-3));
    assert_eq!((state.dt, state.alpha), (0.1, ALPHA_START));
    assert_eq!((state.downhill, state.uphill), (0, 1));
    assert_eq!((step.keep, step.back), (0.0, 0.05));
    assert!((step.push - 0.1).abs() < 1e-7);

    // The time step never falls below its limit.
    for _ in 0..50 {
        state.advance(&uphill, &settings(1e-3));
    }
    assert!(state.dt >= SHORTEST * 0.05 && state.dt < 2.0 * SHORTEST * 0.05);
    for _ in 0..MAX_UPHILL {
        state.advance(&uphill, &settings(1e-3));
    }
    assert!(state.stuck() && !state.converged());
    assert_eq!(state.advance(&uphill, &settings(1e-3)), FireMove::default());
}

#[test]
fn the_time_step_grows_only_after_the_delay_and_up_to_its_limit() {
    let downhill = Totals {
        power: 1.0,
        force_sq: 1.0,
        speed_sq: 1.0,
        max_force_sq: 1.0,
    };
    let mut state = FireState::default();
    let first = state.advance(&downhill, &settings(1e-3));
    // Velocities from before the search do not count.
    assert_eq!((first.keep, first.back, state.uphill), (0.0, 0.0, 1));
    for _ in 0..DELAY {
        state.advance(&downhill, &settings(1e-3));
    }
    assert_eq!((state.dt, state.alpha), (0.05, ALPHA_START));
    state.advance(&downhill, &settings(1e-3));
    assert_eq!(state.dt, 0.05 * GROW);
    for _ in 0..100 {
        state.advance(&downhill, &settings(1e-3));
    }
    assert_eq!(state.dt, 0.5);
}

/// The Rosenbrock function has a long curved valley, in which steepest descent crawls.
#[test]
fn the_search_follows_a_curved_valley_to_its_minimum() {
    let gradient = |[x, y]: [f64; 2]| {
        let steep = y - x * x;
        [-2.0 * (1.0 - x) - 40.0 * x * steep, 20.0 * steep]
    };
    let (state, x) = search(gradient, [-1.2, 1.0], settings(1e-5), 5_000);
    assert!(state.converged() && state.max_force <= 1e-5, "{state:?}");
    assert!(
        (x[0] - 1.0).abs() < 1e-4 && (x[1] - 1.0).abs() < 1e-4,
        "{x:?}"
    );
    assert!(state.evaluations < 2_000, "{state:?}");
}

#[test]
fn a_configuration_without_forces_has_converged_at_once() {
    let mut state = FireState::default();
    let step = state.advance(&Totals::default(), &settings(0.0));
    assert!(state.converged());
    assert_eq!((step, state.evaluations), (FireMove::default(), 1));
    let report = Minimization::new(&state, 0.0, None);
    assert!(report.converged && report.force_evaluations == 1);
}
