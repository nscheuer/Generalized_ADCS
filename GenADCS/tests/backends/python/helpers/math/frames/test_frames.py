import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.frames import (
    body_to_inertial,
    body_to_inertial_matrix,
    gcrf_to_ecef_matrix,
    gcrf_to_teme_matrix,
    inertial_to_body,
    inertial_to_body_matrix,
    teme_to_gcrf_matrix,
    transform_covariance,
    transform_vector,
)


def test_identity_quaternion_gives_identity_matrices() -> None:
    q = np.array([1.0, 0, 0, 0])
    np.testing.assert_allclose(inertial_to_body_matrix(q), np.eye(3), atol=1e-15)
    np.testing.assert_allclose(body_to_inertial_matrix(q), np.eye(3), atol=1e-15)


def test_quarter_turn_and_inverse_vector_transforms() -> None:
    # Scalar-first Hamilton quaternion for +90 degrees about z.
    q = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    vector_i = np.array([1.0, 0, 0])
    body = inertial_to_body(vector_i, q)
    np.testing.assert_allclose(body, [0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(body_to_inertial(body, q), vector_i, atol=1e-14)
    np.testing.assert_allclose(
        body_to_inertial_matrix(q), inertial_to_body_matrix(q).T, atol=1e-15
    )


def test_rotation_matrix_is_orthogonal_and_proper() -> None:
    q = np.array([0.3, -0.4, 0.1, 0.5], dtype=np.float64)
    q /= np.linalg.norm(q)
    matrix = inertial_to_body_matrix(q)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-14)


def test_vector_transform_matches_matrix_multiplication() -> None:
    matrix = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    vector = np.array([2.0, 3, 4])
    np.testing.assert_array_equal(transform_vector(vector, matrix), matrix @ vector)


def test_covariance_transform_preserves_symmetry_and_psd() -> None:
    matrix = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    covariance = np.array([[4.0, 1, 0], [1, 2, 0], [0, 0, 3]])
    transformed = transform_covariance(covariance, matrix)
    np.testing.assert_allclose(transformed, matrix @ covariance @ matrix.T)
    np.testing.assert_allclose(transformed, transformed.T, atol=1e-14)
    assert np.linalg.eigvalsh(transformed).min() >= -1e-14


def test_low_level_quaternion_kernel_requires_normalized_input_for_rotation() -> None:
    # This kernel applies the quaternion polynomial directly and deliberately
    # does not normalize or validate; callers own that precondition.
    zero_result = inertial_to_body_matrix(np.zeros(4, dtype=np.float64))
    np.testing.assert_array_equal(zero_result, np.zeros((3, 3)))
    q = np.array([0.3, -0.4, 0.1, 0.5], dtype=np.float64)
    q /= np.linalg.norm(q)
    matrix = inertial_to_body_matrix(q)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-14)
    with pytest.raises((ValueError, TypeError)):
        inertial_to_body_matrix(np.array([1.0, 0.0, 0.0]))


def test_kernels_accept_noncontiguous_inputs_and_return_finite_values() -> None:
    q = np.array([1.0, 8, 0, 8, 0, 8, 0, 8])[::2]
    v = np.array([2.0, 8, 3, 8, 4, 8])[::2]
    result = inertial_to_body(v, q)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))


def test_covariance_transform_handles_diagonal_and_dense_inputs() -> None:
    dcm = np.eye(3)
    diagonal = np.diag([1.0, 2, 3])
    np.testing.assert_array_equal(transform_covariance(diagonal, dcm), diagonal)
    dense = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(transform_covariance(dense, dcm), dense)


def test_precession_and_nutation_direction_in_2026() -> None:
    # 2026-01-01T00:00:00 TT (t ~ 0.26 centuries): the celestial pole of date
    # precesses westward toward +X_GCRF and the vernal equinox toward -Y/-Z_GCRF.
    jd_2026 = 2461041.5
    teme_to_gcrf = teme_to_gcrf_matrix(jd_2026)
    pole_in_gcrf = teme_to_gcrf @ np.array([0.0, 0.0, 1.0])
    equinox_in_gcrf = teme_to_gcrf @ np.array([1.0, 0.0, 0.0])
    assert 0.002 < pole_in_gcrf[0] < 0.004
    assert -0.007 < equinox_in_gcrf[1] < -0.004
    assert -0.004 < equinox_in_gcrf[2] < -0.002
    gcrf_to_ecef = gcrf_to_ecef_matrix(jd_2026, jd_2026)
    np.testing.assert_allclose(gcrf_to_ecef @ gcrf_to_ecef.T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(
        gcrf_to_teme_matrix(jd_2026).T, teme_to_gcrf, atol=1e-14
    )
