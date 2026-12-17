use crate::{integrate_rk4_native, integrate_rk4_observed, rk4_vec, tick_index, Runtime};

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
fn coupled_rk4_step_and_short_integration_advance_attitude_and_orbit() {
    let runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let stepped = rk4_vec(&initial, 2_451_545.0, 1.0, &runtime).unwrap();
    assert!((stepped[0] - 0.05_f64.cos()).abs() < 1e-8);
    assert!((stepped[3] + 0.05_f64.sin()).abs() < 1e-8);
    assert!(stepped[8] > 0.0);

    let (times, states) = integrate_rk4_native(
        initial,
        2_451_545.0,
        0.25,
        1.1,
        &runtime,
        false,
        500,
        3,
        || Ok::<(), ()>(()),
    )
    .unwrap();
    assert_eq!(times.len(), 3);
    assert!((times[2] - 1.1).abs() < 1e-12);
    assert!((states[2][0] - 0.055_f64.cos()).abs() < 1e-9);
    assert!((states[2][3] + 0.055_f64.sin()).abs() < 1e-9);
    assert!(states[2][8] > 0.0);
}

// Expected ticks are integer arithmetic: a schedule that ticks every `every`
// steps ticks at whole step k exactly when k % every == 0, as tick k / every.
#[test]
fn tick_index_follows_the_step_count_past_2_23_ticks() {
    let dt = 0.1;
    for every in [1_usize, 3] {
        // At dt = 0.1 s, tick 10,485,762's time over the tick interval misses a
        // whole number by more than 1e-9, so the time-based rule skipped it.
        let tick = 10_485_762_u64;
        let step = tick as usize * every;
        let ratio = step as f64 * dt / (dt * every as f64);
        assert!((ratio - ratio.round()).abs() >= 1e-9);
        assert_eq!(tick_index(Some(step), every), Some(tick));
        assert_eq!(
            tick_index(Some(step + 1), every),
            (every == 1).then_some(tick + 1)
        );
    }
    let steps = 10_485_000..=10_600_000_usize;
    let skipped_by_time = steps
        .clone()
        .filter(|&k| {
            let ratio = k as f64 * dt / dt;
            (ratio - ratio.round()).abs() >= 1e-9
        })
        .count();
    assert!(skipped_by_time > 0);
    assert!(steps
        .into_iter()
        .all(|k| tick_index(Some(k), 1) == Some(k as u64)));
    assert_eq!(tick_index(Some(0), 4), Some(0));
    assert_eq!(tick_index(Some(6), 4), None);
    assert_eq!(tick_index(Some(8), 0), None);
    assert_eq!(tick_index(None, 1), None);
}

#[test]
fn coupled_rk4_observer_gets_the_whole_step_count() {
    let mut runtime = torque_free_runtime();
    let initial = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0,
    ];
    let mut seen = Vec::new();
    integrate_rk4_observed(
        initial,
        2_451_545.0,
        0.25,
        1.1,
        &mut runtime,
        false,
        500,
        3,
        || Ok::<(), ()>(()),
        |_, _, _, step, _| {
            seen.push(step);
            Ok(false)
        },
    )
    .unwrap();
    // Four whole 0.25 s steps, then a 0.1 s remainder step to tf off the grid.
    assert_eq!(seen, [Some(0), Some(1), Some(2), Some(3), Some(4), None]);
}

#[test]
fn circular_orbit_and_spin_match_at_every_saved_sample() {
    let runtime = torque_free_runtime();
    let radius = 7e6_f64;
    let n = (runtime.mu / radius.powi(3)).sqrt();
    let v = n * radius;
    let initial = vec![
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        radius,
        0.0,
        0.0,
        0.0,
        0.8 * v,
        0.6 * v,
    ];
    let (times, states) = integrate_rk4_native(
        initial,
        2_451_545.0,
        2.0,
        600.0,
        &runtime,
        false,
        500,
        5,
        || Ok::<(), ()>(()),
    )
    .unwrap();
    assert_eq!(times.len(), 61);
    assert_eq!(states.len(), times.len());
    for (i, y) in states.iter().enumerate() {
        let t = 10.0 * i as f64;
        assert_eq!(times[i], t);
        assert_eq!(y.len(), 13);
        let (s, c) = (n * t).sin_cos();
        let (half_s, half_c) = (0.005 * t).sin_cos();
        let sign = (y[0] * half_c - y[3] * half_s).signum();
        let q = [sign * half_c, 0.0, 0.0, -sign * half_s];
        let pos = [radius * c, 0.8 * radius * s, 0.6 * radius * s];
        let vel = [-v * s, 0.8 * v * c, 0.6 * v * c];
        for j in 0..4 {
            assert!((y[j] - q[j]).abs() < 1e-9);
        }
        for j in 0..3 {
            assert!((y[j + 4] - [0.0, 0.0, 0.01][j]).abs() < 1e-14);
            assert!((y[j + 7] - pos[j]).abs() < 1e-3);
            assert!((y[j + 10] - vel[j]).abs() < 1e-6);
        }
    }
}

/// Wiring check against the public Rust model APIs. Separate model tests check
/// their physics. Here a cyclic rotation makes a frame swap visible, and zero
/// angular velocity removes the gyroscopic term from the acceleration.
#[test]
fn coupled_derivative_uses_the_same_loads_as_the_standalone_models() {
    let jd = 2_451_545.0;
    let q = [0.5, 0.5, 0.5, 0.5];
    let pos = [4e6, -5e6, -3e6];
    let vel = [6000., 2000., 4000.];
    let mut state = [0.; 13];
    state[..4].copy_from_slice(&q);
    state[7..10].copy_from_slice(&pos);
    state[10..].copy_from_slice(&vel);

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../kernels/environment/ephemeris/de421/de421.bsp");
    let p = Runtime {
        inertia: [[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]],
        inverse_inertia: [[0.5, 0., 0.], [0., 1. / 3., 0.], [0., 0., 0.25]],
        normals: vec![[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]],
        arms: vec![[0., 0., 0.1], [0.2, 0., 0.], [0., 0.3, 0.]],
        areas: vec![1., 2., 3.],
        drag_coefficients: vec![2.2; 3],
        optical_coefficients: vec![[0.3, 0.5, 0.2]; 3],
        dipole: [0.02, -0.05, 0.07],
        drag_force: true,
        drag_torque: true,
        srp_force: true,
        srp_torque: true,
        gravity_gradient: true,
        third_body: true,
        atmosphere: atmosphere_native::NativeAtmosphere::Smad(atmosphere_native::SmadTable::new()),
        ephemeris: Some(ephemeris_native::NativeEphemeris::from_path(&path).unwrap()),
        magnetic: Some(magnetic_native::NativeMagneticField::igrf14().unwrap()),
        ..torque_free_runtime()
    };
    p.validate().unwrap();

    let tdb = magnetic_native::native_tdb_jd(jd).unwrap();
    let body = |id| {
        p.ephemeris
            .as_ref()
            .unwrap()
            .position_km(id, tdb)
            .unwrap()
            .map(|x| x * 1000.)
    };
    let (sun, moon) = (body(0), body(2));
    let third = dynamics_native::lunisolar_acceleration_native(
        pos,
        sun,
        moon,
        dynamics_native::SUN_MU_M3_S2,
        dynamics_native::MOON_MU_M3_S2,
    )
    .unwrap();
    assert_eq!(crate::third_body_acceleration(pos, jd, &p).unwrap(), third);

    let wind = atmosphere_native::native_corotation(pos);
    let (drag, drag_torque) = dynamics_native::drag_model::projected_area::projected_area_drag(
        std::array::from_fn(|i| vel[i] - wind[i]),
        q,
        p.atmosphere.density(pos, jd).unwrap(),
        &p.normals,
        Some(&p.arms),
        &p.areas,
        &p.drag_coefficients,
    )
    .unwrap();
    // Both the spacecraft and the Sun lie on the sunlit side of Earth.
    let srp = dynamics_native::srp_model::projected_area_srp_force(
        pos,
        sun,
        q,
        &p.normals,
        &p.areas,
        &p.optical_coefficients,
        1.,
    )
    .unwrap();
    let srp_torque = dynamics_native::srp_model::projected_area_srp_torque(
        pos,
        sun,
        q,
        &p.normals,
        &p.arms,
        &p.areas,
        &p.optical_coefficients,
        1.,
    )
    .unwrap();
    let gradient =
        dynamics_native::gravity_gradient_model::static_model::static_gravity_gradient_torque(
            pos, q, p.inertia, p.mu,
        )
        .unwrap();
    let field = p
        .magnetic
        .as_ref()
        .unwrap()
        .field_inertial_tesla(pos, jd)
        .unwrap();
    let residual =
        dynamics_native::residual_dipole_model::static_residual_dipole_torque(p.dipole, field, q)
            .unwrap();
    for load in [
        drag,
        drag_torque,
        srp,
        srp_torque,
        gradient,
        residual,
        third,
    ] {
        assert_ne!(load, [0.; 3]);
    }

    let gravity = gravity_native::native_acceleration(pos, p.mu, p.radius, &p.zonals).unwrap();
    let dy = crate::derivative_vec(&state, jd, &p).unwrap();
    for i in 0..3 {
        let accel = gravity[i] + third[i] + (drag[i] + srp[i]) / p.mass;
        let torque = drag_torque[i] + srp_torque[i] + gradient[i] + residual[i];
        assert!((dy[10 + i] - accel).abs() < 2e-15);
        assert!((dy[4 + i] - torque / p.inertia[i][i]).abs() < 1e-19);
    }
}
