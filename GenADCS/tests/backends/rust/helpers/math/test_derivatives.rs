use super::*;
use pyo3::IntoPyObjectExt;
fn vector(_py: Python<'_>, value: &Bound<'_, PyAny>) -> Vec<f64> {
    value.call_method0("tolist").unwrap().extract().unwrap()
}
fn matrix(_py: Python<'_>, value: &Bound<'_, PyAny>) -> Vec<Vec<f64>> {
    value.call_method0("tolist").unwrap().extract().unwrap()
}
fn near(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= tolerance,
            "{actual:?} != {expected:?} (tol {tolerance})"
        );
    }
}
fn matrix_near(actual: &[Vec<f64>], expected: &[Vec<f64>], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        near(a, e, tolerance);
    }
}
fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
/// Body-from-inertial quaternion `[w, x, y, z]` of `[BN] = R1(roll) R2(pitch) R3(yaw)`, built
/// from elementary rotations and read off with the trace formula.
fn body_from_inertial([roll, pitch, yaw]: [f64; 3]) -> [f64; 4] {
    let r1 = [
        [1., 0., 0.],
        [0., roll.cos(), roll.sin()],
        [0., -roll.sin(), roll.cos()],
    ];
    let r2 = [
        [pitch.cos(), 0., -pitch.sin()],
        [0., 1., 0.],
        [pitch.sin(), 0., pitch.cos()],
    ];
    let r3 = [
        [yaw.cos(), yaw.sin(), 0.],
        [-yaw.sin(), yaw.cos(), 0.],
        [0., 0., 1.],
    ];
    let bn = matmul3(matmul3(r1, r2), r3);
    let w = 0.5 * (1.0 + bn[0][0] + bn[1][1] + bn[2][2]).sqrt();
    assert!(w > 0.3);
    [
        w,
        (bn[2][1] - bn[1][2]) / (4.0 * w),
        (bn[0][2] - bn[2][0]) / (4.0 * w),
        (bn[1][0] - bn[0][1]) / (4.0 * w),
    ]
}
fn rotated(py: Python<'_>, q: &[f64], v: &[f64]) -> Vec<f64> {
    let qo = q.to_vec().into_py_any(py).unwrap();
    let vo = v.to_vec().into_py_any(py).unwrap();
    vector(
        py,
        _rotate_vector(py, qo.bind(py), vo.bind(py))
            .unwrap()
            .bind(py),
    )
}

#[test]
fn quaternion_derivatives_and_rate_matrix_are_consistent() {
    Python::attach(|py| {
        let mut q = [0.72, -0.2, 0.31, 0.57];
        let qnorm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        q.iter_mut().for_each(|x| *x /= qnorm);
        let omega = [0.4, -0.7, 0.2];
        let q_obj = q.to_vec().into_py_any(py).unwrap();
        let w_obj = omega.to_vec().into_py_any(py).unwrap();
        let qdot = quaternion_derivative(py, q_obj.bind(py), w_obj.bind(py)).unwrap();
        let qdot = vector(py, qdot.bind(py));
        let rate = quaternion_rate_matrix(py, q_obj.bind(py)).unwrap();
        let rate = matrix(py, rate.bind(py));
        let expected: Vec<f64> = rate
            .iter()
            .map(|row| row.iter().zip(omega).map(|(a, b)| a * b).sum())
            .collect();
        near(&qdot, &expected, 1e-14);
        let qdot_obj = qdot.clone().into_py_any(py).unwrap();
        let recovered =
            angular_velocity_from_quaternion_derivative(py, q_obj.bind(py), qdot_obj.bind(py))
                .unwrap();
        near(&vector(py, recovered.bind(py)), &omega, 1e-14);
        assert!(q.iter().zip(&qdot).map(|(a, b)| a * b).sum::<f64>().abs() < 1e-14);
        assert_eq!((rate.len(), rate[0].len()), (4, 3));

        let raw = [0.4, -1.2, 0.7, 2.0];
        let raw_obj = raw.to_vec().into_py_any(py).unwrap();
        let jacobian_obj = quaternion_normalization_jacobian(py, raw_obj.bind(py)).unwrap();
        let jacobian = matrix(py, jacobian_obj.bind(py));
        let step = 1e-7;
        let mut finite_diff = vec![vec![0.0; 4]; 4];
        for column in 0..4 {
            let mut plus = raw;
            let mut minus = raw;
            plus[column] += step;
            minus[column] -= step;
            let p: f64 = plus.iter().map(|x| x * x).sum::<f64>().sqrt();
            let m: f64 = minus.iter().map(|x| x * x).sum::<f64>().sqrt();
            for row in 0..4 {
                finite_diff[row][column] = (plus[row] / p - minus[row] / m) / (2.0 * step);
            }
        }
        matrix_near(&jacobian, &finite_diff, 2e-8);
        let radial: Vec<f64> = jacobian
            .iter()
            .map(|row| row.iter().zip(raw).map(|(a, b)| a * b).sum())
            .collect();
        near(&radial, &[0.0; 4], 1e-13);
        let zero = vec![0.0; 4].into_py_any(py).unwrap();
        assert!(quaternion_normalization_jacobian(py, zero.bind(py)).is_err());

        let rotation_jacobian_obj = rotated_vector_quaternion_jacobian(
            py,
            q_obj.bind(py),
            vec![1.3, -0.7, 2.1].into_py_any(py).unwrap().bind(py),
        )
        .unwrap();
        let rotation_jacobian = matrix(py, rotation_jacobian_obj.bind(py));
        let input_vector = [1.3, -0.7, 2.1];
        let mut rotation_fd = vec![vec![0.0; 4]; 3];
        for column in 0..4 {
            let mut plus = q;
            let mut minus = q;
            plus[column] += step;
            minus[column] -= step;
            let p = rotated(py, &plus, &input_vector);
            let m = rotated(py, &minus, &input_vector);
            for row in 0..3 {
                rotation_fd[row][column] = (p[row] - m[row]) / (2.0 * step);
            }
        }
        matrix_near(&rotation_jacobian, &rotation_fd, 3e-7);

        // quaternion_to_euler321: angles of the body relative to the inertial frame.
        let euler = |q: [f64; 4]| -> Vec<f64> {
            vector(
                py,
                quaternion_to_euler321(py, q.to_vec().into_py_any(py).unwrap().bind(py))
                    .unwrap()
                    .bind(py),
            )
        };
        let pi_2 = std::f64::consts::FRAC_PI_2;
        for (angles, tolerance) in [
            ([0.0, 0.0, 0.0], 1e-14),
            ([0.0, 0.0, pi_2], 1e-14), // body yawed +90 deg about +z
            ([pi_2, 0.0, 0.0], 1e-14),
            ([0.0, 0.7, 0.0], 1e-14),
            ([0.4, -0.3, 1.1], 1e-14), // general case
            ([-2.5, 1.2, -2.9], 1e-13),
            ([0.4, pi_2 - 1e-3, 1.1], 1e-9), // near gimbal lock
            ([0.4, -pi_2 + 1e-3, 1.1], 1e-9),
        ] {
            near(&euler(body_from_inertial(angles)), &angles, tolerance);
        }

        // A body yawed +90 deg about +z has q_body_from_inertial = [c, 0, 0, -s].
        let half = std::f64::consts::FRAC_1_SQRT_2;
        near(
            &body_from_inertial([0.0, 0.0, pi_2]),
            &[half, 0., 0., -half],
            1e-15,
        );
        near(&euler([half, 0., 0., -half]), &[0., 0., pi_2], 1e-14);

        // At the pitch singularity the sine is clamped and the output stays finite.
        for sign in [1.0, -1.0] {
            let singular = euler([half, 0., -sign * (half + 1e-15), 0.]);
            assert!(singular.iter().all(|value| value.is_finite()));
            assert!((singular[1] - sign * pi_2).abs() <= 1e-12);
        }
    });
}
