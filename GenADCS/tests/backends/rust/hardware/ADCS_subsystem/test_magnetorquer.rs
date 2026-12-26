use super::*;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;

#[test]
fn defaults_mutability_and_noise_bias_validation() {
    Python::attach(|py| {
        let position = PyList::new(py, [1, 2, 3]).unwrap();
        let mut torquer = Magnetorquer::new(
            py,
            position.clone().into_py_any(py).unwrap(),
            (0, 0, 1).into_py_any(py).unwrap(),
            0.2,
            None,
            0.0,
            0.0,
            true,
            None,
        )
        .unwrap();
        assert!(torquer.position.bind(py).is(position));
        assert_eq!(torquer.max_dipole, 0.2);
        assert_eq!(torquer.noise(), 0.0);
        assert_eq!(torquer.bias(), 0.0);
        assert_eq!(
            torquer
                .misalignment
                .bind(py)
                .extract::<(f64, f64, f64)>()
                .unwrap(),
            (0.0, 0.0, 0.0)
        );
        torquer.max_dipole = 0.3;
        torquer.set_noise(0.02).unwrap();
        torquer.set_bias(0.05).unwrap();
        assert_eq!(torquer.max_dipole, 0.3);
        assert_eq!(torquer.noise(), 0.02);
        assert_eq!(torquer.bias(), 0.05);
        assert!(torquer.set_noise(-1.0).is_err());
    });
}

#[test]
fn axis_is_the_unit_vector_and_zero_or_non_finite_is_rejected() {
    // (0, -3, 4) has length 5; (2, 0, 0) points along +x.
    let unit = magnetorquer_axis([0.0, -3.0, 4.0]).unwrap();
    assert!(unit[0] == 0.0 && (unit[1] + 0.6).abs() <= 1e-16 && (unit[2] - 0.8).abs() <= 1e-16);
    assert_eq!(magnetorquer_axis([2.0, 0.0, 0.0]), Ok([1.0, 0.0, 0.0]));
    let message = Err("magnetorquer orientation must be a nonzero finite vector");
    assert_eq!(magnetorquer_axis([0.0, 0.0, 0.0]), message);
    assert_eq!(magnetorquer_axis([0.0, f64::NAN, 1.0]), message);
    assert_eq!(magnetorquer_axis([f64::INFINITY, 0.0, 0.0]), message);
}

#[test]
fn max_dipole_must_be_finite_and_positive() {
    let torquer = |max_dipole: f64| {
        MagnetorquerConfig::new(
            [0.0; 3],
            [0.0, 0.0, 1.0],
            max_dipole,
            [0.0; 3],
            0.0,
            0.0,
            true,
        )
    };
    assert_eq!(torquer(0.2).unwrap().max_dipole, 0.2);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            torquer(bad).unwrap_err(),
            "max_dipole must be finite and positive"
        );
    }
}
