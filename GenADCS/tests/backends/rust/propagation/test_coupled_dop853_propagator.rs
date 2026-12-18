use crate::{
    derivative_vec, dop853_vec, integrate_dop853_native, integrate_dop853_observed, Runtime,
};

const _: () = assert!(crate::MAX_DOP853_TRIALS == 2_147_483_647);

fn torque_free_runtime() -> Runtime {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: eye,
        inverse_inertia: eye,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        drag_force: false,
        drag_torque: false,
        sentman: None,
        srp_force: false,
        srp_torque: false,
        gravity_gradient: false,
        third_body: false,
        space_weather: Default::default(),
        atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
        ephemeris: None,
        magnetic: None,
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: eye,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        body_disturbances: crate::BodyDisturbances::default(),
    }
}

#[test]
fn coupled_dop853_observer_gets_the_whole_step_count_at_stops() {
    // Stops every 1,048,577 steps of 10 us; stop 10 ends step 10,485,770, past
    // 2^23, where elapsed time over dt is a whole number only to within an ulp.
    let every = 1_048_577_usize;
    let dt = 1e-5;
    let mut runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let mut seen = Vec::new();
    integrate_dop853_observed(
        initial,
        2_451_545.0,
        dt,
        10.0 * every as f64 * dt,
        &mut runtime,
        1e-9,
        vec![1e-12; 13],
        1.0,
        1e-6,
        false,
        500,
        every,
        || Ok::<(), ()>(()),
        |_, _, recorded, step, _| {
            seen.push((recorded, step));
            Ok(false)
        },
    )
    .unwrap();
    let stops: Vec<usize> = seen.iter().filter_map(|&(_, step)| step).collect();
    assert_eq!(stops, (0..=10).map(|k| k * every).collect::<Vec<_>>());
    // Steps between stops end off the step grid and are not recorded.
    assert!(seen.len() > stops.len());
    assert!(seen
        .iter()
        .all(|&(recorded, step)| recorded == step.is_some()));
}

#[test]
fn coupled_dop853_attempt_and_short_integration_succeed() {
    let runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let deriv = derivative_vec(&initial, 2_451_545.0, &runtime).unwrap();
    let atol = vec![1e-12; 13];
    let (next, _f_next, err) =
        dop853_vec(&initial, &deriv, 2_451_545.0, 0.5, &runtime, 1e-9, &atol).unwrap();
    assert!(err.is_finite() && err >= 0.0);
    assert!((next[0] - 0.025_f64.cos()).abs() < 1e-10);

    // The SciPy reference in test_dop853_embedded_error_and_endpoint_derivative
    // gives 0.0641769507 for 12 s. A fifth-order RMS alone would give 32.18.
    let (trial, slope, error) =
        dop853_vec(&initial, &deriv, 2_451_545.0, 12.0, &runtime, 1e-9, &atol).unwrap();
    assert!((error - 0.0641769507).abs() < 1e-8);
    assert!((slope[3] + 0.05 * trial[0]).abs() < 1e-12);
    assert!((slope[7] - trial[10]).abs() < 1e-12);

    let (times, states) = integrate_dop853_native(
        initial,
        2_451_545.0,
        0.5,
        1.0,
        &runtime,
        1e-9,
        atol,
        10.0,
        1e-6,
        false,
        500,
        1,
        || Ok::<(), ()>(()),
    )
    .unwrap();
    assert!((times.last().unwrap() - 1.0).abs() < 1e-12);
    assert!((states.last().unwrap()[0] - 0.05_f64.cos()).abs() < 1e-10);
    assert!(states.last().unwrap()[8] > 0.0);
}

// Stop k must be k * record_every * dt, never a running sum of step sizes, and the
// last stop exactly tf. With record_every = 1 the stop is exactly k * dt; otherwise
// it may differ by the rounding of that product (1e-15 relative). 1200 s is past the
// ~741 s where an accumulated clock drifts more than 1e-9 * dt off a dt = 0.1 s grid.
// A max_step that divides dt ends steps within round-off of a stop (0.2 + 0.1 rounds
// onto 3 * 0.1), which must still be flagged as the stop, and at dt = 0.2 the last
// step onto tf. The torque-free spin about z at 0.1 rad/s has q0(t) = cos(0.05 t).
#[test]
fn coupled_dop853_stops_stay_on_the_dt_grid() {
    let runtime = torque_free_runtime();
    let tf = 1200.0;
    for (dt, record_every, max_step) in [
        (0.1, 1usize, 10.0),
        (0.3, 1, 10.0),
        (0.25, 1, 10.0),
        (0.1, 3, 10.0),
        (0.1, 1, 0.1),
        (0.1, 1, 0.05),
        (0.1, 1, 0.1 / 3.0),
        (0.3, 1, 0.3),
        (0.2, 1, 0.2),
        (0.1, 3, 0.1),
    ] {
        let initial = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
        ];
        let (times, states) = integrate_dop853_native(
            initial,
            2_451_545.0,
            dt,
            tf,
            &runtime,
            1e-9,
            vec![1e-12; 13],
            max_step,
            1e-6,
            false,
            500,
            record_every,
            || Ok::<(), ()>(()),
        )
        .unwrap();
        let steps = (tf / dt).round() as usize;
        assert_eq!(times.len(), steps / record_every + 1, "dt {dt}");
        for (k, t) in times[..times.len() - 1].iter().enumerate() {
            let stop = (k * record_every) as f64 * dt;
            let tol = if record_every == 1 { 0.0 } else { 1e-15 * stop };
            assert!((t - stop).abs() <= tol, "dt {dt} stop {k}: {t} vs {stop}");
        }
        assert_eq!(*times.last().unwrap(), tf, "dt {dt} max_step {max_step}");
        assert!((states.last().unwrap()[0] - (0.05 * tf).cos()).abs() < 1e-7);
    }
}

#[test]
fn dop853_observes_intermediate_stops_without_retaining_them() {
    // Stop every two steps, record every six. Check a partial final step,
    // a terminal sensor tick between outputs and a terminal output tick.
    for tf in [3.125, 3.5, 4.5] {
        let mut runtime = torque_free_runtime();
        let initial = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
        ];
        let mut seen = Vec::new();
        let mut saved = Vec::new();
        let (times, states) = crate::integrate_dop853_scheduled(
            initial, 2_451_545.0, 0.25, tf, &mut runtime, 1e-9, vec![1e-12; 13],
            1.0, 1e-6, false, 500, 2, 6, || Ok::<(), ()>(()),
            |t, _, recorded, step, _| {
                if let Some(k) = step {
                    seen.push(k);
                }
                if recorded {
                    saved.push(t);
                }
                Ok(false)
            },
        )
        .unwrap();
        let expected: Vec<_> = (0..=(tf * 4.0) as usize).step_by(2).collect();
        assert_eq!(seen, expected);
        assert_eq!(times, vec![0.0, 1.5, 3.0, tf]);
        assert_eq!(saved, times);
        assert_eq!(states.len(), times.len());
        for (t, state) in times.iter().zip(states) {
            assert!((state[0] - (0.05 * t).cos()).abs() < 1e-10);
        }
    }
}

#[test]
fn dense_output_between_control_ticks() {
    // The torque switches at 0.5 and 1 s. The observation at 0.75 must
    // see the old command even after the step to 1 s has been accepted.
    let mut runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let mut ticks = Vec::new();
    let mut saved = Vec::new();
    let (times, states) = crate::integrate_dop853_scheduled(
        initial,
        2_451_545.0,
        0.25,
        3.125,
        &mut runtime,
        1e-9,
        vec![1e-12; 13],
        1.0,
        1e-6,
        false,
        500,
        2,
        3,
        || Ok::<(), ()>(()),
        |t, _, recorded, step, rt| {
            if let Some(k) = step {
                ticks.push(k);
                let torque = if k == 2 { 0.01 } else { 0.0 };
                rt.body_disturbances.torque_b.set([0., 0., torque]);
            }
            if recorded {
                saved.push(t);
                if t == 0.75 {
                    assert_eq!(rt.body_disturbances.torque_b.get()[2], 0.01);
                }
            }
            Ok(step.is_some())
        },
    )
    .unwrap();
    assert_eq!(ticks, [0, 2, 4, 6, 8, 10, 12]);
    assert_eq!(saved, [0., 0.75, 1.5, 2.25, 3., 3.125]);
    assert_eq!(times, saved);
    for (t, state) in times.iter().zip(states) {
        let pulse = (t - 0.5).clamp(0., 0.5);
        let coast = (t - 1.).max(0.);
        let angle = 0.1 * t + 0.005 * (pulse * pulse + coast);
        assert!((state[6] - (0.1 + 0.01 * pulse)).abs() < 1e-12);
        assert!((state[3] + (angle / 2.).sin()).abs() < 1e-10);
    }
}
