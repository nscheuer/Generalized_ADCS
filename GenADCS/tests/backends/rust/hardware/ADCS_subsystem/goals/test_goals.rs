use ephemeris_native::NativeEphemeris;
use frames_native::inertial_to_body_matrix_native;
use math_native::utc_jd_to_tdb_jd_native;

use super::goal::{
    validate_quaternion, validate_reference_state, validate_vector, Goal, DEFAULT_MU,
};
use super::sun_goal::default_de421_path;
use super::{
    AlongTrackGoal, AngularRateGoal, CoordinateFMCGoal, CoordinateGoal, CrossTrackGoal, NadirGoal,
    NoGoal, QuaternionGoal, SunGoal, TwoVectorGoal, VectorGoal, VelocityGoal, ZenithGoal,
};

fn circular_equatorial_state() -> [f64; 13] {
    let r = 7_000_000.0;
    let v = (DEFAULT_MU / r).sqrt();
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, v, 0.0]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn norm4(q: [f64; 4]) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn body_axis_in_inertial(q: [f64; 4], axis: [f64; 3]) -> [f64; 3] {
    let dcm_b_i = inertial_to_body_matrix_native(q);
    let dcm_i_b = dcm_b_i.transpose();
    let v = dcm_i_b * nalgebra::Vector3::new(axis[0], axis[1], axis[2]);
    [v[0], v[1], v[2]]
}

#[test]
fn test_validation_helpers() {
    let valid = circular_equatorial_state();
    assert!(validate_reference_state(&valid).is_ok());
    assert!(validate_reference_state(&valid[..12]).is_err());

    let mut bad_nan = valid;
    bad_nan[7] = f64::NAN;
    assert!(validate_reference_state(&bad_nan).is_err());

    let mut zero_q = valid;
    zero_q[0] = 0.0;
    assert!(validate_reference_state(&zero_q).is_err());

    let q = validate_quaternion([2.0, 0.0, 0.0, 0.0]).unwrap();
    assert!((q[0] - 1.0).abs() < 1e-12);
    assert!(validate_quaternion([0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(validate_quaternion([1.0, f64::INFINITY, 0.0, 0.0]).is_err());

    let v = validate_vector([0.0, 3.0, 4.0], "v").unwrap();
    assert!((norm3(v) - 1.0).abs() < 1e-12);
    assert!(validate_vector([0.0, 0.0, 0.0], "v").is_err());
    assert!(validate_vector([1.0, f64::NAN, 0.0], "v").is_err());
}

#[test]
fn test_no_goal() {
    let goal = NoGoal::new();
    let (q, r) = goal
        .reference(&circular_equatorial_state(), 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(q.is_none());
    assert!(r.is_none());
    assert!(goal.reference(&[0.0; 10], 2451545.0, DEFAULT_MU).is_err());
}

#[test]
fn test_quaternion_goal() {
    let goal = QuaternionGoal::new([2.0, 0.0, 0.0, 0.0], None).unwrap();
    let (q, r) = goal
        .reference(&circular_equatorial_state(), 2451545.0, DEFAULT_MU)
        .unwrap();
    assert_eq!(q.unwrap(), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(r.unwrap(), [0.0, 0.0, 0.0]);

    let custom_rate = [0.01, -0.02, 0.03];
    let goal2 = QuaternionGoal::new([0.0, 1.0, 1.0, 0.0], Some(custom_rate)).unwrap();
    let (q2, r2) = goal2
        .reference(&circular_equatorial_state(), 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!((norm4(q2.unwrap()) - 1.0).abs() < 1e-12);
    assert_eq!(r2.unwrap(), custom_rate);

    assert!(QuaternionGoal::new([0.0; 4], None).is_err());
    assert!(QuaternionGoal::new([1.0, 0.0, 0.0, 0.0], Some([f64::NAN, 0.0, 0.0])).is_err());
}

#[test]
fn test_angular_rate_goal() {
    let rate = [0.1, -0.2, 0.3];
    let goal = AngularRateGoal::new(rate).unwrap();
    let (q, r) = goal
        .reference(&circular_equatorial_state(), 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(q.is_none());
    assert_eq!(r.unwrap(), rate);

    assert!(AngularRateGoal::new([0.0, f64::INFINITY, 0.0]).is_err());
}

#[test]
fn test_vector_and_two_vector_goals() {
    let state = circular_equatorial_state();
    // Unconstrained roll (default) allows +X inertial without roll error
    let vg_free = VectorGoal::new([1.0, 0.0, 0.0], None, None, None, false).unwrap();
    let (qf, rf) = vg_free.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
    let qf = qf.unwrap();
    assert!((norm4(qf) - 1.0).abs() < 1e-12);
    assert_eq!(rf.unwrap(), [0.0, 0.0, 0.0]);
    assert!(dot3(body_axis_in_inertial(qf, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]) > 1.0 - 1e-12);

    // Align body +Z to inertial +X, with +X roll to +Y -> body +Y = +Z
    let vg = VectorGoal::new(
        [1.0, 0.0, 0.0],
        Some([0.0, 0.0, 1.0]),
        Some([0.0, 1.0, 0.0]),
        Some([1.0, 0.0, 0.0]),
        true,
    )
    .unwrap();
    let (q, r) = vg.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
    let q = q.unwrap();
    assert!((norm4(q) - 1.0).abs() < 1e-12);
    assert_eq!(r.unwrap(), [0.0, 0.0, 0.0]);
    let z_inert = body_axis_in_inertial(q, [0.0, 0.0, 1.0]);
    assert!(dot3(z_inert, [1.0, 0.0, 0.0]) > 1.0 - 1e-12);
    let x_inert = body_axis_in_inertial(q, [1.0, 0.0, 0.0]);
    assert!(dot3(x_inert, [0.0, 1.0, 0.0]) > 1.0 - 1e-12);

    // Parallel roll rejected when constrain_roll = true
    assert!(VectorGoal::new([1.0, 0.0, 0.0], None, None, None, true).is_err());
    assert!(VectorGoal::new(
        [0.0, 1.0, 0.0],
        Some([1.0, 0.0, 0.0]),
        Some([1.0, 0.0, 0.0]),
        Some([1.0, 0.0, 0.0]),
        true,
    )
    .is_err());

    let tvg = TwoVectorGoal::new(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    )
    .unwrap();
    let (tq, tr) = tvg.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
    let tq = tq.unwrap();
    assert_eq!(tr.unwrap(), [0.0, 0.0, 0.0]);
    assert!(dot3(body_axis_in_inertial(tq, [0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]) > 1.0 - 1e-12);
    assert!(dot3(body_axis_in_inertial(tq, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]) > 1.0 - 1e-12);

    assert!(TwoVectorGoal::new(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .is_err());
    assert!(TwoVectorGoal::new(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 0.0, -3.0]],
    )
    .is_err());
}

#[test]
fn test_orbit_goals() {
    let state = circular_equatorial_state();
    let r_mag = 7_000_000.0_f64;
    let mean_motion = (DEFAULT_MU / r_mag.powi(3)).sqrt();

    let (q, rate) = NadirGoal::new()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    let q = q.unwrap();
    let rate = rate.unwrap();
    assert!((norm4(q) - 1.0).abs() < 1e-12);
    assert!(dot3(body_axis_in_inertial(q, [0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0]) > 1.0 - 1e-12);
    assert!((norm3(rate) - mean_motion).abs() < 1e-12);

    let (qz, rz) = ZenithGoal::new()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(dot3(body_axis_in_inertial(qz.unwrap(), [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]) > 1.0 - 1e-12);
    assert!((norm3(rz.unwrap()) - mean_motion).abs() < 1e-12);

    let (qa, ra) = AlongTrackGoal::new()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(dot3(body_axis_in_inertial(qa.unwrap(), [0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]) > 1.0 - 1e-12);
    assert!((norm3(ra.unwrap()) - mean_motion).abs() < 1e-12);

    let (qc, rc) = CrossTrackGoal::new()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(dot3(body_axis_in_inertial(qc.unwrap(), [0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]) > 1.0 - 1e-12);
    assert!(norm3(rc.unwrap()) < 1e-12);

    let (qc_r, rc_r) = CrossTrackGoal::with_options(None, true)
        .unwrap()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(dot3(body_axis_in_inertial(qc_r.unwrap(), [0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]) > 1.0 - 1e-12);
    assert!((norm3(rc_r.unwrap()) - mean_motion).abs() < 1e-12);

    let (qv, rv) = VelocityGoal::new()
        .reference(&state, 2451545.0, DEFAULT_MU)
        .unwrap();
    assert!(dot3(body_axis_in_inertial(qv.unwrap(), [0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]) > 1.0 - 1e-12);
    assert!((norm3(rv.unwrap()) - mean_motion).abs() < 1e-12);

    // Invalid epoch_jd and zero position
    assert!(NadirGoal::new()
        .reference(&state, f64::NAN, DEFAULT_MU)
        .is_err());
    let mut zero_pos = state;
    zero_pos[7] = 0.0;
    assert!(NadirGoal::new()
        .reference(&zero_pos, 2451545.0, DEFAULT_MU)
        .is_err());
}

#[test]
fn test_sun_goal() {
    let state = circular_equatorial_state();
    let epoch_jd = 2451545.0;
    let sun_goal = SunGoal::new().unwrap();
    let (q, rate) = sun_goal.reference(&state, epoch_jd, DEFAULT_MU).unwrap();
    let q = q.unwrap();
    let rate = rate.unwrap();
    assert!((norm4(q) - 1.0).abs() < 1e-12);
    assert!(rate.iter().all(|v| v.is_finite()));

    // Verify body +Z aligns with Sun vector from DE421
    let eph = NativeEphemeris::from_path(&default_de421_path()).unwrap();
    let tdb_jd = utc_jd_to_tdb_jd_native(epoch_jd).unwrap();
    let sun_km = eph.position_km(0, tdb_jd).unwrap();
    let sun_rel = [
        sun_km[0] * 1000.0 - state[7],
        sun_km[1] * 1000.0 - state[8],
        sun_km[2] * 1000.0 - state[9],
    ];
    let n = norm3(sun_rel);
    let sun_dir = [sun_rel[0] / n, sun_rel[1] / n, sun_rel[2] / n];
    let z_inert = body_axis_in_inertial(q, [0.0, 0.0, 1.0]);
    assert!(dot3(z_inert, sun_dir) > 1.0 - 1e-12);
}

#[test]
fn test_coordinate_goal() {
    assert!(CoordinateGoal::new(-91.0, 0.0, None).is_err());
    assert!(CoordinateGoal::new(91.0, 0.0, None).is_err());
    assert!(CoordinateGoal::new(0.0, -181.0, None).is_err());
    assert!(CoordinateGoal::new(0.0, 181.0, None).is_err());
    assert!(CoordinateGoal::new(0.0, 0.0, Some(-7000.0)).is_err());
    assert!(CoordinateGoal::new(f64::NAN, 0.0, None).is_err());

    let eq = CoordinateGoal::new(0.0, 0.0, Some(0.0)).unwrap();
    assert!((eq.target_ecef_m[0] - 6378137.0).abs() < 1e-6);
    assert!(eq.target_ecef_m[1].abs() < 1e-9);
    assert!(eq.target_ecef_m[2].abs() < 1e-9);

    let state = circular_equatorial_state();
    let (q, rate) = eq.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
    let q = q.unwrap();
    let rate = rate.unwrap();
    assert!((norm4(q) - 1.0).abs() < 1e-12);
    assert!(rate.iter().all(|v| v.is_finite()));
    assert!(norm3(rate) > 0.0);

    assert!(eq.reference(&state, f64::INFINITY, DEFAULT_MU).is_err());
}

// ---- CoordinateFMCGoal: forward-motion compensation -----------------------

const WGS84_A: f64 = 6378137.0;
const WGS84_B: f64 = WGS84_A * (1.0 - 1.0 / 298.257223563);
const FMC_EPOCH_JD: f64 = 2461000.5;

/// State `t` seconds after a 500 km, 51.6 deg circular orbit crosses its node.
fn fmc_orbit_state(t: f64) -> [f64; 13] {
    let radius = 6_878_137.0_f64;
    let rate = (DEFAULT_MU / radius.powi(3)).sqrt();
    let inclination = 51.6_f64.to_radians();
    let (s, c) = (rate * t).sin_cos();
    let in_plane = [0.0, inclination.cos(), inclination.sin()];
    let mut state = [0.0; 13];
    state[0] = 1.0;
    state[7] = radius * c;
    state[8] = radius * s * in_plane[1];
    state[9] = radius * s * in_plane[2];
    state[10] = -radius * rate * s;
    state[11] = radius * rate * c * in_plane[1];
    state[12] = radius * rate * c * in_plane[2];
    state
}

fn fmc_inertial_to_fixed(t: f64) -> nalgebra::Matrix3<f64> {
    let jd = FMC_EPOCH_JD + t / 86400.0;
    frames_native::ecef_to_gcrf_matrix_native(jd, jd, 0.0, 0.0).transpose()
}

/// Ellipsoid point on the line from Earth's centre to the satellite.
fn fmc_sub_point(t: f64) -> nalgebra::Vector3<f64> {
    let state = fmc_orbit_state(t);
    let direction = (fmc_inertial_to_fixed(t)
        * nalgebra::Vector3::new(state[7], state[8], state[9]))
    .normalize();
    let radius = 1.0
        / ((direction[0] * direction[0] + direction[1] * direction[1]) / (WGS84_A * WGS84_A)
            + direction[2] * direction[2] / (WGS84_B * WGS84_B))
            .sqrt();
    direction * radius
}

fn fmc_dcm(goal: &dyn Goal, t: f64) -> (nalgebra::Matrix3<f64>, [f64; 3]) {
    let (q, rate) = goal
        .reference(&fmc_orbit_state(t), FMC_EPOCH_JD + t / 86400.0, DEFAULT_MU)
        .unwrap();
    (inertial_to_body_matrix_native(q.unwrap()), rate.unwrap())
}

/// First intersection of the boresight with the ellipsoid, Earth-fixed.
fn fmc_footprint(goal: &dyn Goal, t: f64) -> nalgebra::Vector3<f64> {
    let state = fmc_orbit_state(t);
    let (dcm, _) = fmc_dcm(goal, t);
    let to_fixed = fmc_inertial_to_fixed(t);
    let origin = to_fixed * nalgebra::Vector3::new(state[7], state[8], state[9]);
    let direction = to_fixed * dcm.row(2).transpose();
    let scale = nalgebra::Vector3::new(1.0 / WGS84_A, 1.0 / WGS84_A, 1.0 / WGS84_B);
    let o = origin.component_mul(&scale);
    let d = direction.component_mul(&scale);
    let (a, b, c) = (d.dot(&d), 2.0 * o.dot(&d), o.dot(&o) - 1.0);
    let discriminant = b * b - 4.0 * a * c;
    assert!(discriminant >= 0.0);
    origin + direction * ((-b - discriminant.sqrt()) / (2.0 * a))
}

fn fmc_nadir_dcm(t: f64) -> nalgebra::Matrix3<f64> {
    let state = fmc_orbit_state(t);
    let z = -nalgebra::Vector3::new(state[7], state[8], state[9]).normalize();
    let velocity = nalgebra::Vector3::new(state[10], state[11], state[12]);
    let x = (velocity - z * velocity.dot(&z)).normalize();
    let y = z.cross(&x);
    nalgebra::Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()])
}

#[test]
fn test_coordinate_goal_boresight() {
    // The chosen body axis points at the coordinate, and the frame and rate
    // are the +Z frame rotated by the hand-written minimal rotation
    // (+X: e_z -> e_x about +Y; -Z: 180 degrees about +X).
    let state = circular_equatorial_state();
    let jd = 2451545.0;
    let plain = CoordinateGoal::new(10.0, 20.0, Some(0.5))
        .unwrap()
        .with_constrain_roll(true);
    assert_eq!(plain.boresight(), [0.0, 0.0, 1.0]);
    let (q0, w0) = plain.reference(&state, jd, DEFAULT_MU).unwrap();
    let (q0, w0) = (q0.unwrap(), w0.unwrap());
    let dcm0 = inertial_to_body_matrix_native(q0);
    let los = [dcm0[(2, 0)], dcm0[(2, 1)], dcm0[(2, 2)]];

    let r_plus_x = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    let r_minus_z = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    for (b, r) in [([2.0, 0.0, 0.0], r_plus_x), ([0.0, 0.0, -1.0], r_minus_z)] {
        let goal = plain.with_boresight(Some(b)).unwrap();
        let b_hat = [b[0] / norm3(b), b[1] / norm3(b), b[2] / norm3(b)];
        assert_eq!(goal.boresight(), b_hat);
        let (q, w) = goal.reference(&state, jd, DEFAULT_MU).unwrap();
        let (q, w) = (q.unwrap(), w.unwrap());
        let dcm = inertial_to_body_matrix_native(q);
        for i in 0..3 {
            for j in 0..3 {
                let expected: f64 = (0..3).map(|k| r[i][k] * dcm0[(k, j)]).sum();
                assert!((dcm[(i, j)] - expected).abs() < 1e-12);
            }
            let expected_w: f64 = (0..3).map(|k| r[i][k] * w0[k]).sum();
            assert!((w[i] - expected_w).abs() < 1e-15);
            // Column i of dcm^T b equals the line of sight.
            let pointed: f64 = (0..3).map(|k| dcm[(k, i)] * b_hat[k]).sum();
            assert!((pointed - los[i]).abs() < 1e-12);
        }
    }

    let s = 1.0 / 3.0_f64.sqrt();
    let oblique = plain.with_boresight(Some([1.0, 1.0, 1.0])).unwrap();
    let (q3, _) = oblique.reference(&state, jd, DEFAULT_MU).unwrap();
    let dcm3 = inertial_to_body_matrix_native(q3.unwrap());
    for i in 0..3 {
        let pointed = s * (dcm3[(0, i)] + dcm3[(1, i)] + dcm3[(2, i)]);
        assert!((pointed - los[i]).abs() < 1e-12);
    }

    // An explicit +Z leaves the reference bit-identical.
    let explicit_z = plain.with_boresight(Some([0.0, 0.0, 1.0])).unwrap();
    let (qz, wz) = explicit_z.reference(&state, jd, DEFAULT_MU).unwrap();
    assert_eq!(qz.unwrap(), q0);
    assert_eq!(wz.unwrap(), w0);

    assert!(plain.with_boresight(Some([0.0, 0.0, 0.0])).is_err());
    assert!(plain.with_boresight(Some([f64::NAN, 0.0, 1.0])).is_err());
}

#[test]
fn test_coordinate_fmc_goal() {
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(0.0), None).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(0.99), None).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(-1.0), None).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(f64::NAN), None).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(f64::INFINITY), None).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(2.0), Some(0.0)).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(2.0), Some(90.0)).is_err());
    assert!(CoordinateFMCGoal::new(0.0, 0.0, None, Some(2.0), Some(f64::NAN)).is_err());
    let defaults = CoordinateFMCGoal::new(10.0, 20.0, None, None, None).unwrap();
    assert_eq!(defaults.fmc_level, 1.0);
    assert_eq!(defaults.max_off_nadir_deg, 45.0);

    // Target: the ground point under the satellite at t = 0 (closest approach).
    let target = fmc_sub_point(0.0);
    let e2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
    let lat = target[2]
        .atan2((1.0 - e2) * target[0].hypot(target[1]))
        .to_degrees();
    let lon = target[1].atan2(target[0]).to_degrees();

    // Level 1 is nadir pointing, in and out of the pass.
    let fmc1 = CoordinateFMCGoal::new(lat, lon, Some(0.0), Some(1.0), None).unwrap().with_constrain_roll(true);
    for t in [-900.0, -40.0, 0.0, 70.0] {
        let (dcm, _) = fmc_dcm(&fmc1, t);
        assert!((dcm - fmc_nadir_dcm(t)).norm() < 1e-7);
    }

    // Overflight still occurs at t = 0 when the satellite is climbing.
    let mut state = fmc_orbit_state(0.0);
    state[10] = 0.01 * state[11].hypot(state[12]);
    for level in [1.0, 5.0] {
        let fmc = CoordinateFMCGoal::new(lat, lon, None, Some(level), None).unwrap().with_constrain_roll(true);
        let (q, _) = fmc.reference(&state, FMC_EPOCH_JD, DEFAULT_MU).unwrap();
        let dcm = inertial_to_body_matrix_native(q.unwrap());
        assert!((dcm - fmc_nadir_dcm(0.0)).norm() < 1e-9);
    }

    // Level 4: the footprint is the sub-point of the slowed time t / 4, it moves
    // at a quarter of the ground speed, and it is on the target at t = 0.
    let level = 4.0;
    let fmc = CoordinateFMCGoal::new(lat, lon, Some(0.0), Some(level), None).unwrap().with_constrain_roll(true);
    assert!((fmc_footprint(&fmc, 0.0) - target).norm() < 0.05);
    for t in [-60.0, -20.0, 30.0, 80.0] {
        assert!((fmc_footprint(&fmc, t) - fmc_sub_point(t / level)).norm() < 1.0);
        let footprint_speed = (fmc_footprint(&fmc, t + 0.5) - fmc_footprint(&fmc, t - 0.5)).norm();
        let ground_speed = (fmc_sub_point(t + 0.5) - fmc_sub_point(t - 0.5)).norm();
        assert!(ground_speed > 6000.0);
        assert!((footprint_speed * level / ground_speed - 1.0).abs() < 2e-3);

        // The rate is the derivative of the attitude.
        let step = 0.25;
        let (dcm, rate) = fmc_dcm(&fmc, t);
        let skew = -((fmc_dcm(&fmc, t + step).0 - fmc_dcm(&fmc, t - step).0) / (2.0 * step))
            * dcm.transpose();
        let expected = [
            0.5 * (skew[(2, 1)] - skew[(1, 2)]),
            0.5 * (skew[(0, 2)] - skew[(2, 0)]),
            0.5 * (skew[(1, 0)] - skew[(0, 1)]),
        ];
        assert!(norm3(rate) > 5e-3);
        assert!(norm3([rate[0] - expected[0], rate[1] - expected[1], rate[2] - expected[2]]) < 1e-6);
    }

    // The pass ends at the maximum off-nadir angle; outside it the goal is nadir.
    let narrow = CoordinateFMCGoal::new(lat, lon, Some(0.0), Some(4.0), Some(10.0)).unwrap().with_constrain_roll(true);
    let off_nadir_deg = |t: f64| {
        let state = fmc_orbit_state(t);
        let (dcm, _) = fmc_dcm(&narrow, t);
        let nadir = -nalgebra::Vector3::new(state[7], state[8], state[9]).normalize();
        dcm.row(2).transpose().dot(&nadir).min(1.0).acos().to_degrees()
    };
    let mut largest: f64 = 0.0;
    for i in 0..=960 {
        let angle = off_nadir_deg(-120.0 + 0.25 * i as f64);
        assert!(angle <= 10.0 + 1e-9);
        largest = largest.max(angle);
    }
    assert!(largest > 9.8);
    assert!(off_nadir_deg(-120.0) < 1e-5);
    assert!(off_nadir_deg(120.0) < 1e-5);
    assert!(off_nadir_deg(10.0) > 3.0);

    // A target on the far side of the Earth gives nadir pointing.
    let far_lon = if lon > 0.0 { lon - 180.0 } else { lon + 180.0 };
    let far = CoordinateFMCGoal::new(-lat, far_lon, Some(0.0), Some(4.0), None).unwrap().with_constrain_roll(true);
    assert!((fmc_dcm(&far, 0.0).0 - fmc_nadir_dcm(0.0)).norm() < 1e-7);

    // A very large level stares at the target, like CoordinateGoal.
    let stare_fmc = CoordinateFMCGoal::new(lat, lon, Some(0.0), Some(1.0e6), None).unwrap().with_constrain_roll(true);
    let stare = CoordinateGoal::new(lat, lon, Some(0.0)).unwrap().with_constrain_roll(true);
    for t in [-50.0, 0.0, 60.0] {
        let (dcm_fmc, rate_fmc) = fmc_dcm(&stare_fmc, t);
        let (dcm, rate) = fmc_dcm(&stare, t);
        assert!((dcm_fmc - dcm).norm() < 1e-5);
        // CoordinateGoal differentiates over +/-1 s, good to about 1e-6 rad/s here.
        assert!(
            norm3([rate_fmc[0] - rate[0], rate_fmc[1] - rate[1], rate_fmc[2] - rate[2]]) < 5e-6
        );
    }
}

/// Free roll: the boresight turns to the line of sight by the shortest arc,
/// and the rate is the turn rate of the line of sight, checked against a
/// finite difference of the closed-form satellite and ground motion.
#[test]
fn test_coordinate_goals_free_roll() {
    type V = nalgebra::Vector3<f64>;
    let ecef = V::from(CoordinateGoal::geodetic_to_ecef(2.0, -58.0, 0.0));
    let position = |t: f64| -> V {
        let state = fmc_orbit_state(t);
        V::new(state[7], state[8], state[9])
    };
    let line_of_sight = |t: f64| -> V {
        let spin = nalgebra::Rotation3::from_axis_angle(&V::z_axis(), 7.292115e-5 * t);
        (fmc_inertial_to_fixed(0.0).transpose() * (spin * ecef) - position(t)).normalize()
    };
    let nadir = |t: f64| -> V { -position(t).normalize() };
    let check = |goal: &dyn Goal, direction: &dyn Fn(f64) -> V, b: V, t: f64| {
        let mut state = fmc_orbit_state(t);
        let n = norm4([0.5, -0.3, 0.7, 0.2]);
        for (value, q) in state.iter_mut().zip([0.5, -0.3, 0.7, 0.2]) {
            *value = q / n;
        }
        let (q, w) = goal
            .reference(&state, FMC_EPOCH_JD + t / 86400.0, DEFAULT_MU)
            .unwrap();
        let (dcm, w) = (inertial_to_body_matrix_native(q.unwrap()), V::from(w.unwrap()));
        let z = direction(t);
        assert!((dcm.transpose() * b - z).norm() < 1e-6);
        let now = inertial_to_body_matrix_native([state[0], state[1], state[2], state[3]]);
        let turn = nalgebra::Rotation3::rotation_between(&(now * z), &b).unwrap();
        assert!((dcm - turn.matrix() * now).norm() < 1e-5);
        let z_dot = (direction(t + 0.1) - direction(t - 0.1)) / 0.2;
        assert!(w.dot(&b).abs() < 1e-15);
        assert!((w - dcm * z.cross(&z_dot)).norm() < 2e-6);
    };
    for b in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, -0.8]] {
        let goal = CoordinateGoal::new(2.0, -58.0, None)
            .and_then(|g| g.with_boresight(Some(b)))
            .unwrap()
            .with_constrain_roll(false);
        assert!(!goal.constrain_roll());
        for t in [0.0, 60.0] {
            check(&goal, &line_of_sight, V::from(b), t);
        }
    }
    // The target is outside this narrow pass window, so the goal is nadir.
    let fmc = CoordinateFMCGoal::new(2.0, -58.0, None, Some(4.0), Some(1.0))
        .unwrap()
        .with_constrain_roll(false);
    assert!(!fmc.constrain_roll());
    check(&fmc, &nadir, V::z(), 40.0);

    assert_eq!(
        CoordinateGoal::new(0.0, 0.0, None).unwrap().constrain_roll(),
        CoordinateGoal::DEFAULT_CONSTRAIN_ROLL
    );
    assert_eq!(
        CoordinateFMCGoal::new(0.0, 0.0, None, None, None).unwrap().constrain_roll(),
        CoordinateFMCGoal::DEFAULT_CONSTRAIN_ROLL
    );
}

#[test]
fn test_nadir_rate_and_target_geometry() {
    let state = circular_equatorial_state();
    let n = state[11] / state[7];
    for roll in [false, true] {
        for axis in [[0.0, 0.0, -1.0], [1.0, 2.0, -3.0]] {
            let goal = NadirGoal::with_options(Some(axis), roll).unwrap();
            let (q, w) = goal.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
            let dcm = inertial_to_body_matrix_native(q.unwrap());
            let w = w.unwrap();
            for i in 0..3 {
                assert!((-dcm[(i, 0)] - axis[i] / norm3(axis)).abs() < 2e-14);
                assert!((w[i] - n * dcm[(i, 2)]).abs() < 2e-15);
            }
        }
    }
    let target = CoordinateGoal::new(0.0, 90.0, Some(1.5)).unwrap();
    for (actual, expected) in target.target_ecef_m.iter().zip([0.0, 6379637.0, 0.0]) {
        assert!((actual - expected).abs() < 1e-8);
    }
    let fmc = CoordinateFMCGoal::new(0.0, 90.0, Some(1.5), Some(10.0), None).unwrap();
    let (q, w) = fmc.reference(&state, 2451545.0, DEFAULT_MU).unwrap();
    assert!(w.unwrap().iter().all(|v| v.is_finite()));
    // The target sits below the satellite's horizon at this epoch, so the
    // goal falls back to nadir pointing: body +Z is the radial direction -X.
    assert!((body_axis_in_inertial(q.unwrap(), [0.0, 0.0, 1.0])[0] + 1.0).abs() < 2e-14);
}

#[test]
fn test_scaled_nonorthogonal_pair_recovers_quarter_turn() {
    let goal = TwoVectorGoal::new(
        [[2.0, -1.0, 0.0], [3.0, 1.0, 2.0]],
        [[1.5, 3.0, 0.0], [-0.2, 0.6, 0.4]],
    )
    .unwrap();
    let (q, w) = goal
        .reference(&circular_equatorial_state(), 2451545.0, DEFAULT_MU)
        .unwrap();
    assert_eq!(w.unwrap(), [0.0; 3]);
    let dcm = inertial_to_body_matrix_native(q.unwrap());
    let expected = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((dcm[(i, j)] - expected[i][j]).abs() < 2e-14);
        }
    }
}
