use super::*;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;

#[test]
fn constructor_fields_defaults_and_noise_bias_validation() {
    Python::attach(|py| {
        let orientation = PyList::new(py, [0, 0, 1]).unwrap();
        let mut wheel = ReactionWheel::new(
            py,
            (1, 0, 0).into_py_any(py).unwrap(),
            orientation.clone().into_py_any(py).unwrap(),
            0.02,
            0.1,
            2.0,
            None,
            0.0,
            0.0,
            true,
            None,
            None,
        )
        .unwrap();
        assert!(wheel.orientation.bind(py).is(orientation));
        assert_eq!(
            (
                wheel.rotational_inertia,
                wheel.max_torque,
                wheel.max_momentum,
                wheel.noise(),
                wheel.bias(),
            ),
            (0.02, 0.1, 2.0, 0.0, 0.0)
        );
        assert_eq!(
            wheel
                .misalignment
                .bind(py)
                .extract::<(f64, f64, f64)>()
                .unwrap(),
            (0.0, 0.0, 0.0)
        );
        wheel.set_noise(0.05).unwrap();
        wheel.set_bias(-0.01).unwrap();
        assert_eq!(wheel.noise(), 0.05);
        assert_eq!(wheel.bias(), -0.01);
        assert!(wheel.set_noise(-0.1).is_err());
        wheel.max_torque = 0.3;
        assert_eq!(wheel.max_torque, 0.3);
    });
}

#[test]
fn axis_is_the_unit_vector_and_zero_or_non_finite_is_rejected() {
    // (3, 0, 4) has length 5; (0, 0, 2) and (0, -0.25, 0) lie on body axes.
    let unit = reaction_wheel_axis([3.0, 0.0, 4.0]).unwrap();
    assert!((unit[0] - 0.6).abs() <= 1e-16 && unit[1] == 0.0 && (unit[2] - 0.8).abs() <= 1e-16);
    assert_eq!(reaction_wheel_axis([0.0, 0.0, 2.0]), Ok([0.0, 0.0, 1.0]));
    assert_eq!(reaction_wheel_axis([0.0, -0.25, 0.0]), Ok([0.0, -1.0, 0.0]));
    let message = Err("reaction wheel orientation must be a nonzero finite vector");
    assert_eq!(reaction_wheel_axis([0.0, 0.0, 0.0]), message);
    assert_eq!(reaction_wheel_axis([0.0, f64::NAN, 1.0]), message);
    assert_eq!(reaction_wheel_axis([f64::INFINITY, 0.0, 0.0]), message);
}

#[test]
fn rotor_inertia_and_limits_must_be_finite_and_positive() {
    let wheel = |inertia: f64, torque: f64, momentum: f64| {
        ReactionWheelData::new(
            vec![0.0; 3],
            vec![0.0, 0.0, 2.0],
            inertia,
            torque,
            momentum,
            vec![0.0; 3],
            0.0,
            0.0,
            true,
        )
    };
    // The stored orientation is the vector the caller gave.
    assert_eq!(
        wheel(0.04, 0.2, 5.0).unwrap().orientation,
        vec![0.0, 0.0, 2.0]
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            wheel(bad, 0.2, 5.0).unwrap_err(),
            "rotational_inertia must be finite and positive"
        );
        assert_eq!(
            wheel(0.04, bad, 5.0).unwrap_err(),
            "max_torque must be finite and positive"
        );
        assert_eq!(
            wheel(0.04, 0.2, bad).unwrap_err(),
            "max_momentum must be finite and positive"
        );
    }
}

#[test]
fn wheel_vector_setters_preserve_both_copies_on_error() {
    Python::attach(|py| {
        let mut wheel = ReactionWheel::new(
            py,
            (0, 0, 0).into_py_any(py).unwrap(),
            (0, 0, 2).into_py_any(py).unwrap(),
            0.02,
            0.1,
            2.0,
            None,
            0.0,
            0.0,
            true,
            None,
            None,
        )
        .unwrap();
        let valid = PyList::new(py, [0.25, -0.75, 2.0]).unwrap();
        wheel
            .set_position(py, valid.clone().into_py_any(py).unwrap())
            .unwrap();
        wheel
            .set_orientation(py, valid.clone().into_py_any(py).unwrap())
            .unwrap();
        wheel
            .set_misalignment(py, valid.clone().into_py_any(py).unwrap())
            .unwrap();
        let before = wheel.native.clone();
        assert_eq!(before.position, [0.25, -0.75, 2.0]);
        assert_eq!(before.orientation, before.position);
        assert_eq!(before.misalignment, before.position);

        assert!(wheel
            .set_position(py, ("bad", 0, 1).into_py_any(py).unwrap())
            .is_err());
        assert!(wheel
            .set_orientation(py, (0, 0, 0).into_py_any(py).unwrap())
            .is_err());
        assert!(wheel
            .set_misalignment(py, (1, 2).into_py_any(py).unwrap())
            .is_err());
        assert_eq!(wheel.native, before);
        assert!(wheel.position.bind(py).is(&valid));
        assert!(wheel.orientation.bind(py).is(&valid));
        assert!(wheel.misalignment.bind(py).is(&valid));
    });
}

#[test]
fn native_wheel_constructor_names_the_invalid_vector() {
    let wheel = |position, orientation, misalignment| {
        ReactionWheelData::new(
            position,
            orientation,
            0.02,
            0.1,
            2.0,
            misalignment,
            0.0,
            0.0,
            true,
        )
    };
    let origin = vec![0.0; 3];
    let axis = vec![0.0, 0.0, 2.0];
    let err = wheel(vec![0.0; 2], axis.clone(), origin.clone()).unwrap_err();
    assert!(err.contains("position"));
    let err = wheel(origin.clone(), vec![0.0; 3], origin.clone()).unwrap_err();
    assert!(err.contains("orientation"));
    let err = wheel(origin, axis, vec![0.0, f64::INFINITY, 0.0]).unwrap_err();
    assert!(err.contains("misalignment"));
}
