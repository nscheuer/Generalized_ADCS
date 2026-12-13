use crate::separate_solver::{integrate_uncoupled_native, integrate_uncoupled_observed};
use crate::Runtime;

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
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        body_disturbances: crate::BodyDisturbances::default(),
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
    }
}

#[test]
fn uncoupled_observer_gets_the_whole_step_count() {
    let mut runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let mut seen = Vec::new();
    integrate_uncoupled_observed(
        initial,
        2_451_545.0,
        0.25,
        1.1,
        &mut runtime,
        -1,
        false,
        500,
        3,
        false,
        || true,
        |_, _, _, step, _| {
            seen.push(step);
            Ok(())
        },
    )
    .unwrap();
    // Four whole 0.25 s steps, then a 0.1 s remainder step to tf off the grid.
    assert_eq!(seen, [Some(0), Some(1), Some(2), Some(3), Some(4), None]);
}

#[test]
fn uncoupled_rk4_and_reference_integrate_short_horizon() {
    let mut runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];

    let (times_rk4, states_rk4) = integrate_uncoupled_native(
        initial.clone(),
        2_451_545.0,
        0.25,
        1.1,
        &mut runtime,
        -1,
        false,
        500,
        3,
        || true,
    )
    .unwrap();
    assert_eq!(times_rk4.len(), 3);
    assert!((times_rk4[2] - 1.1).abs() < 1e-12);
    assert!((states_rk4[2][0] - 0.055_f64.cos()).abs() < 1e-9);
    assert!((states_rk4[2][3] + 0.055_f64.sin()).abs() < 1e-9);
    assert!(states_rk4[2][8] > 0.0);

    let (times_ref, states_ref) = integrate_uncoupled_native(
        initial,
        2_451_545.0,
        0.25,
        0.5,
        &mut runtime,
        0,
        false,
        500,
        1,
        || true,
    )
    .unwrap();
    assert_eq!(times_ref.len(), 3);
    let q_norm: f64 = states_ref[0][..4].iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((q_norm - 1.0).abs() < 1e-12);
    assert!(states_ref[2][8] > 0.0);
}

/// Rotation angle between two unit quaternions of the same convention.
fn attitude_error(q: &[f64], reference: &[f64; 4]) -> f64 {
    let chord = |sign: f64| -> f64 {
        (0..4)
            .map(|i| (q[i] - sign * reference[i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    4.0 * (0.5 * chord(1.0).min(chord(-1.0))).asin()
}

/// Split-solver accuracy: a rigid body under gravity-gradient torque on an
/// eccentric two-body orbit for 2400 s. The reference end state comes from
/// scipy DOP853 (rtol = atol = 1e-13) on one coupled ODE with
/// direction-cosine kinematics, written independently of GenADCS. The Python
/// test tests/backends/python/propagation/test_separate_simulate.py
/// recomputes these numbers with scipy.
#[test]
fn uncoupled_rk4_attitude_is_fourth_order_under_gravity_gradient() {
    let inverse = [
        [1.0 / 12.0, 0.0, 0.0],
        [0.0, 1.0 / 15.0, 0.0],
        [0.0, 0.0, 1.0 / 20.0],
    ];
    let mut runtime = Runtime {
        inertia: [[12.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 20.0]],
        inverse_inertia: inverse,
        inverse_bus_inertia: inverse,
        gravity_gradient: true,
        ..torque_free_runtime()
    };
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.002, -0.003, 0.004, 6.9e6, 0.0, 0.0, 0.0, 5.9e3, 5.2e3,
    ];
    let q_ref = [
        0.874_966_782_585_469_7,
        -0.056_611_947_841_124_055,
        -0.431_338_709_446_690_84,
        0.212_544_429_394_161_13,
    ];
    let rate_ref = [
        -0.002_461_781_035_394_861_6,
        -0.002_437_060_392_385_567,
        0.004_064_426_712_534_823,
    ];
    let mut errors = [0.0; 2];
    let mut rate_error = 0.0;
    for (slot, dt) in [40.0, 20.0].into_iter().enumerate() {
        let (times, states) = integrate_uncoupled_native(
            initial.clone(),
            2_461_000.5,
            dt,
            2400.0,
            &mut runtime,
            -1,
            false,
            500,
            1000,
            || true,
        )
        .unwrap();
        assert!((times.last().unwrap() - 2400.0).abs() < 1e-9);
        let last = states.last().unwrap();
        errors[slot] = attitude_error(&last[..4], &q_ref);
        rate_error = (0..3)
            .map(|i| (last[4 + i] - rate_ref[i]).powi(2))
            .sum::<f64>()
            .sqrt();
    }
    // Halving dt must cut the error about 16 times. With the orbit frozen
    // across the stages the scheme is first order: 2.8e-4 rad at dt = 20 s
    // here, 2.5 times less than at dt = 40 s.
    let order = (errors[0] / errors[1]).log2();
    assert!(errors[1] < 1e-6, "errors {errors:?} rad");
    assert!(
        (3.8..=4.2).contains(&order),
        "errors {errors:?} rad, order {order}"
    );
    assert!(rate_error < 1e-9, "rate error {rate_error} rad/s");
}

/// The split solver advances the orbit with the two-body Keplerian step, so it
/// cannot apply a force. It must refuse a runtime that holds an orbit force or
/// thruster thrust, for RK4 and reference attitude alike.
#[test]
fn uncoupled_rejects_orbit_forces_and_thrust() {
    let thruster = |thrust: f64, enabled: bool| Runtime {
        thruster_axes: vec![[1.0, 0.0, 0.0]],
        thruster_arms: vec![[0.0; 3]],
        thruster_thrust: vec![thrust],
        thruster_enabled: vec![enabled],
        ..torque_free_runtime()
    };
    let rejected = [
        (
            "zonal gravity terms",
            Runtime {
                zonals: vec![1.0826e-3, 0.0, 0.0, 0.0, 0.0],
                ..torque_free_runtime()
            },
        ),
        (
            "a drag force",
            Runtime {
                drag_force: true,
                ..torque_free_runtime()
            },
        ),
        (
            "an SRP force",
            Runtime {
                srp_force: true,
                ..torque_free_runtime()
            },
        ),
        (
            "a third-body force",
            Runtime {
                third_body: true,
                ..torque_free_runtime()
            },
        ),
        ("thruster thrust", thruster(0.5, true)),
        ("thruster thrust", thruster(0.5, false)),
    ];
    let initial = circular_initial_state();
    for (dropped, mut runtime) in rejected {
        for reference_mode in [-1, 0] {
            let error = integrate_uncoupled_native(
                initial.clone(),
                2_461_000.5,
                1.0,
                600.0,
                &mut runtime,
                reference_mode,
                false,
                500,
                1,
                || true,
            )
            .unwrap_err();
            assert!(
                error.contains(&format!("cannot apply {dropped}")),
                "mode {reference_mode}: {error}"
            );
        }
    }
}

const CIRCULAR_RADIUS_M: f64 = 6_878_137.0;
const CIRCULAR_INCLINATION_RAD: f64 = 0.9;

fn circular_initial_state() -> Vec<f64> {
    let speed = (3.986_004_418e14_f64 / CIRCULAR_RADIUS_M).sqrt();
    vec![
        1.0,
        0.0,
        0.0,
        0.0,
        0.001,
        -0.002,
        0.003,
        CIRCULAR_RADIUS_M,
        0.0,
        0.0,
        0.0,
        speed * CIRCULAR_INCLINATION_RAD.cos(),
        speed * CIRCULAR_INCLINATION_RAD.sin(),
    ]
}

/// Runtimes with no orbit force still run and follow the closed-form circular
/// two-body orbit r(t) = r0 (cos nt, sin nt cos i, sin nt sin i),
/// n = sqrt(mu / r0^3).
#[test]
fn uncoupled_without_orbit_forces_flies_the_two_body_orbit() {
    let accepted = [
        torque_free_runtime(),
        Runtime {
            gravity_gradient: true,
            ..torque_free_runtime()
        },
        Runtime {
            zonals: vec![0.0; 5],
            ..torque_free_runtime()
        },
        Runtime {
            thruster_axes: vec![[1.0, 0.0, 0.0]],
            thruster_arms: vec![[0.0; 3]],
            thruster_thrust: vec![0.0],
            thruster_enabled: vec![true],
            ..torque_free_runtime()
        },
    ];
    let tf = 600.0;
    let angle = (3.986_004_418e14_f64 / CIRCULAR_RADIUS_M.powi(3)).sqrt() * tf;
    let expected = [
        CIRCULAR_RADIUS_M * angle.cos(),
        CIRCULAR_RADIUS_M * angle.sin() * CIRCULAR_INCLINATION_RAD.cos(),
        CIRCULAR_RADIUS_M * angle.sin() * CIRCULAR_INCLINATION_RAD.sin(),
    ];
    for mut runtime in accepted {
        for reference_mode in [-1, 0] {
            let (times, states) = integrate_uncoupled_native(
                circular_initial_state(),
                2_461_000.5,
                1.0,
                tf,
                &mut runtime,
                reference_mode,
                false,
                500,
                1,
                || true,
            )
            .unwrap();
            assert_eq!(*times.last().unwrap(), tf);
            let last = states.last().unwrap();
            let miss = (0..3)
                .map(|i| (last[7 + i] - expected[i]).powi(2))
                .sum::<f64>()
                .sqrt();
            // 4.5e6 m of arc; the universal-variable step is good to about 1e-9 of it.
            assert!(miss < 1e-4, "mode {reference_mode}: off the two-body orbit by {miss} m");
        }
    }
}

/// With `ignore_thruster_force` the split solver accepts thrusters: the default
/// refusal names the opt-in, the thruster torque r x F acts on the attitude and
/// the orbit stays the thruster-free two-body orbit. From rest, a torque along a
/// principal axis gives omega(dt) = I^-1 tau dt exactly.
#[test]
fn uncoupled_thruster_opt_in_applies_torque_not_force() {
    const THRUST: f64 = 0.01;
    const ARM: f64 = 0.1;
    const IZZ: f64 = 0.05;
    // One thruster: +x thrust at +y arm, tau = (0, ARM, 0) x (F, 0, 0)
    // = (0, 0, -ARM F). Two: add -x thrust at -y arm, the same torque again
    // and the opposite force.
    let runtime = |thrusters: usize| {
        let inertia = [[0.13, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, IZZ]];
        let inverse = [[1.0 / 0.13, 0.0, 0.0], [0.0, 1.0 / 0.10, 0.0], [0.0, 0.0, 1.0 / IZZ]];
        let signs = [1.0, -1.0];
        Runtime {
            mass: 12.0,
            inertia,
            inverse_inertia: inverse,
            inverse_bus_inertia: inverse,
            thruster_axes: (0..thrusters).map(|i| [signs[i], 0.0, 0.0]).collect(),
            thruster_arms: (0..thrusters).map(|i| [0.0, signs[i] * ARM, 0.0]).collect(),
            thruster_thrust: vec![THRUST; thrusters],
            thruster_enabled: vec![true; thrusters],
            ..torque_free_runtime()
        }
    };
    let mut initial = circular_initial_state();
    initial[4..7].copy_from_slice(&[0.0; 3]);
    let run = |runtime: &mut Runtime, ignore: bool| {
        integrate_uncoupled_observed(
            initial.clone(),
            2_461_000.5,
            1.0,
            1.0,
            runtime,
            -1,
            false,
            500,
            1,
            ignore,
            || true,
            |_, _, _, _, _| Ok(()),
        )
    };
    let refusal = run(&mut runtime(1), false).unwrap_err();
    assert!(
        refusal.contains("use a CoupledSolver")
            && refusal.contains("Solver(ignore_thruster_force=True)"),
        "{refusal}"
    );
    let mut drag = Runtime {
        drag_force: true,
        ..runtime(1)
    };
    assert!(run(&mut drag, true).unwrap_err().contains("cannot apply a drag force"));

    let (_, free) = run(&mut runtime(0), false).unwrap();
    let free_orbit = &free.last().unwrap()[7..13];
    for thrusters in [1, 2] {
        let (times, states) = run(&mut runtime(thrusters), true).unwrap();
        assert_eq!(*times.last().unwrap(), 1.0);
        let last = states.last().unwrap();
        let expected = [0.0, 0.0, -(thrusters as f64) * ARM * THRUST / IZZ];
        for axis in 0..3 {
            assert!(
                (last[4 + axis] - expected[axis]).abs() < 1e-15,
                "{thrusters} thrusters: rate {:?} vs {expected:?}",
                &last[4..7]
            );
        }
        assert_eq!(&last[7..13], free_orbit, "{thrusters} thrusters moved the orbit");
    }
}
