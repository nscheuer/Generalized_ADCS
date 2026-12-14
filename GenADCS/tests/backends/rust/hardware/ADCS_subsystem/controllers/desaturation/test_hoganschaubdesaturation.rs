use nalgebra::DMatrix;

use crate::controllers::desaturation::{
    hogan_schaub_mtq_dump, hogan_schaub_u0, DesatTarget, Desaturation, HoganSchaubManagement,
    NoDesaturation,
};
use crate::controllers::SensorConfig;

fn mag_config() -> SensorConfig {
    let mut sc = SensorConfig::default();
    sc.code.push(1);
    sc.orientation.push([1.0, 0.0, 0.0, 0.0]);
    sc.enabled.push(true);
    sc.offsets.push(0);
    sc
}

#[test]
fn test_hogan_schaub_validation_and_u0() {
    assert!(HoganSchaubManagement::new(0.0, 0.0, 0.0).is_err());
    assert!(HoganSchaubManagement::new(0.5, f64::NAN, 0.0).is_err());

    let hs = HoganSchaubManagement::new(0.5, 0.1, 0.2).unwrap();
    assert_eq!(hs.target_momentum(), Some(0.1));
    let p = hs.to_params();
    assert!((p[0] - 0.5).abs() < 1e-12);
    assert!((p[1] - 0.1).abs() < 1e-12);
    assert!((p[2] - 0.2).abs() < 1e-12);

    let p0 = NoDesaturation.to_params();
    assert_eq!(p0, vec![0.0, 0.0, 0.0]);

    let u0 = hogan_schaub_u0(&[0.3, -0.1, 0.1], 0.5, &[0.1; 3]);
    assert!((u0[0] - 0.1).abs() < 1e-12);
    assert!((u0[1] + 0.1).abs() < 1e-12);
    assert!(u0[2].abs() < 1e-12);
}

#[test]
fn test_per_wheel_target_validation() {
    assert!(HoganSchaubManagement::new_per_wheel(0.5, vec![0.1, f64::NAN, 0.0], 0.0).is_err());
    assert!(HoganSchaubManagement::new_per_wheel(0.5, vec![0.1, f64::INFINITY], 0.0).is_err());
    assert!(HoganSchaubManagement::new_per_wheel(0.5, vec![], 0.0).is_err());

    let t = vec![0.1, -0.2, 0.0, 0.05];
    let hs = HoganSchaubManagement::new_per_wheel(0.5, t.clone(), 0.2).unwrap();
    assert_eq!(hs.target, DesatTarget::PerWheel(t.clone()));
    assert_eq!(hs.target_momentum(), None);
    assert!(hs.to_params()[1].is_nan());
    assert_eq!(hs.target_vector(4).unwrap(), t);
    assert!(hs.target_vector(3).is_err());

    // A scalar target broadcasts; NoDesaturation gives zeros.
    let scalar = HoganSchaubManagement::new(0.5, 0.02, 0.0).unwrap();
    assert_eq!(scalar.target_vector(4).unwrap(), vec![0.02; 4]);
    assert_eq!(NoDesaturation.target_vector(3).unwrap(), vec![0.0; 3]);
}

#[test]
fn test_per_wheel_u0() {
    // u_0 = k (h - h*) = 0.5 * ([0.3, -0.1, 0.1, 0.05] - [0.1, -0.2, 0, 0.05]).
    let u0 = hogan_schaub_u0(&[0.3, -0.1, 0.1, 0.05], 0.5, &[0.1, -0.2, 0.0, 0.05]);
    let expected = [0.1, 0.05, 0.05, 0.0];
    for (u, e) in u0.iter().zip(expected) {
        assert!((u - e).abs() < 1e-15);
    }
}

#[test]
fn test_per_wheel_mtq_dump() {
    // Three orthogonal wheels: H_err = h - t = [0.2, 0.1, 0.1].
    // B = [0, 0, 2e-5]: H_err x B = [2e-6, -4e-6, 0], |B|^2 = 4e-10,
    // m = 2e-6 / 4e-10 * [2e-6, -4e-6, 0] = [0.01, -0.02, 0].
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut dipole = [0.0; 3];
    hogan_schaub_mtq_dump(
        &[0.3, -0.1, 0.1],
        &axes,
        2e-6,
        &[0.1, -0.2, 0.0],
        &[0.0, 0.0, 2e-5],
        &mag_config(),
        &DMatrix::identity(3, 3),
        &[1.0; 3],
        &mut dipole,
    );
    for (d, e) in dipole.iter().zip([0.01, -0.02, 0.0]) {
        assert!((d - e).abs() < 1e-15);
    }
}

#[test]
fn test_scalar_and_broadcast_vector_are_bitwise_equal() {
    let h = [0.31, -0.17, 0.05, 0.123];
    let s3 = 1.0 / 3.0_f64.sqrt();
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s3, s3, s3]];
    let t = HoganSchaubManagement::new(0.37, 0.021, 0.0)
        .unwrap()
        .target_vector(4)
        .unwrap();
    assert_eq!(t, vec![0.021; 4]);

    // Reference: the scalar formula gain * (h_i - t) written out per wheel.
    let u0 = hogan_schaub_u0(&h, 0.37, &t);
    for i in 0..4 {
        assert_eq!(u0[i], 0.37 * (h[i] - 0.021));
    }

    let b = [1.3e-5, -2.1e-5, 0.7e-5];
    let mut dip = [0.0; 3];
    hogan_schaub_mtq_dump(
        &h,
        &axes,
        1e-5,
        &t,
        &b,
        &mag_config(),
        &DMatrix::identity(3, 3),
        &[10.0; 3],
        &mut dip,
    );
    let mut e = [0.0; 3];
    for w in 0..4 {
        let diff = h[w] - 0.021;
        for j in 0..3 {
            e[j] += axes[w][j] * diff;
        }
    }
    let s = 1e-5 / (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    let expected = [
        s * (e[1] * b[2] - e[2] * b[1]),
        s * (e[2] * b[0] - e[0] * b[2]),
        s * (e[0] * b[1] - e[1] * b[0]),
    ];
    assert_eq!(dip, expected);
}
