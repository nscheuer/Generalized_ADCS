//! Fine Sun/Earth sensor "reading expected" kernels against closed forms.
//! The general-geometry spread is a numpy finite difference of the atan2
//! angle model (200000 Monte Carlo draws of the error give 0.03018 and
//! 0.02229 rad).
use super::kernels as k;

const ID: [f64; 4] = [1., 0., 0., 0.];
const P: k::Mat3 = [
    [4e-4, 1e-4, -5e-5],
    [1e-4, 9e-4, 2e-4],
    [-5e-5, 2e-4, 2.5e-4],
];

fn q(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let s = (angle / 2.).sin() / n;
    [(angle / 2.).cos(), axis[0] * s, axis[1] * s, axis[2] * s]
}

#[test]
fn boresight_spread_is_the_cross_axis_attitude_sigma() {
    // A rotation about body y moves the first angle and a rotation about
    // body x the second; a rotation about z moves neither.
    let sigma = k::fine_direction_angle_sigma(
        [0., 0., 1.],
        ID,
        ID,
        ID,
        [[4e-4, 0., 0.], [0., 9e-4, 0.], [0., 0., 1.]],
    );
    assert!((sigma[0] - 0.03).abs() < 1e-14);
    assert!((sigma[1] - 0.02).abs() < 1e-14);
}

#[test]
fn off_axis_spread_matches_the_closed_form() {
    // Target at angle a from boresight in the x-z plane:
    // var0 = Pyy, var1 = Pxx + Pzz tan(a)^2 - 2 Pxz tan(a).
    let a: f64 = 0.4;
    let t = a.tan();
    let sigma =
        k::fine_direction_angle_sigma([7.0e6 * a.sin(), 0., 7.0e6 * a.cos()], ID, ID, ID, P);
    assert!((sigma[0] - P[1][1].sqrt()).abs() < 1e-14);
    assert!((sigma[1] - (P[0][0] + P[2][2] * t * t - 2. * P[0][2] * t).sqrt()).abs() < 1e-14);
}

#[test]
fn general_geometry_matches_finite_differences() {
    let sigma = k::fine_direction_angle_sigma(
        [0.2, -0.1, 0.97],
        q([0., 0., 1.], 0.3),
        q([0., 1., 0.], 0.2),
        q([1., 0., 0.], -0.1),
        P,
    );
    assert!((sigma[0] - 0.03020828).abs() < 1e-7);
    assert!((sigma[1] - 0.02237417).abs() < 1e-7);
}

fn expected_at(off_deg: f64, sigma_deg: f64, enabled: bool, visible: bool) -> bool {
    let (a, s) = (off_deg.to_radians(), sigma_deg.to_radians());
    k::fine_direction_expected(
        [a.sin(), 0., a.cos()],
        ID,
        ID,
        ID,
        [30f64.to_radians(); 2],
        [[0.; 3], [0., s * s, 0.], [0.; 3]],
        3.0,
        enabled,
        visible,
    )
}

#[test]
fn expected_needs_the_margin_inside_the_field_of_view() {
    // 20 deg off boresight, 30 deg half-angle, margin 3 sigma:
    // 20 + 3 * 3.3 = 29.9 is inside, 20 + 3 * 3.4 = 30.2 is not.
    assert!(expected_at(20., 0.0, true, true));
    assert!(expected_at(20., 3.3, true, true));
    assert!(!expected_at(20., 3.4, true, true));
    assert!(!expected_at(20., 3.3, false, true)); // sensor off
    assert!(!expected_at(20., 3.3, true, false)); // eclipse
    assert!(!expected_at(40., 0.0, true, true)); // outside the field of view
    assert!(!expected_at(180., 0.0, true, true)); // behind the sensor
}

#[test]
fn expected_checks_each_axis_and_needs_a_direction() {
    let p = [[1e-4, 0., 0.], [0., 1e-4, 0.], [0., 0., 1e-4]];
    let fov = [30f64.to_radians(), 10f64.to_radians()];
    let a = 20f64.to_radians();
    let expected = |d: [f64; 3]| k::fine_direction_expected(d, ID, ID, ID, fov, p, 3.0, true, true);
    assert!(expected([a.sin(), 0., a.cos()])); // 20 + 1.7 < 30 on the wide axis
    assert!(!expected([0., a.sin(), a.cos()])); // 20 > 10 on the narrow axis
    assert!(!expected([0., 0., 0.]));
}
