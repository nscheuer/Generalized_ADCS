"""Python-to-native conversion of the C++ and Rust Sentman bindings."""

from typing import Any

import numpy as np
import pytest

DEFAULTS = (900.0, 300.0, 0.93, 16.0)


def test_sentman_functions_accept_numpy_inputs_and_return_arrays(dynamics_backend: Any) -> None:
    velocity = np.array([0.0, 0.0, 7500.0], dtype=np.float32)
    quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    arms = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    areas = np.array([2.0, 1.0], dtype=np.float32)
    force = dynamics_backend.sentman_drag_force(velocity, quaternion, 1e-11, normals, areas, *DEFAULTS)
    torque = dynamics_backend.sentman_drag_torque(velocity, quaternion, 1e-11, normals, arms, areas, *DEFAULTS)
    faces = dynamics_backend.sentman_face_forces(velocity, 1e-11, normals, areas, *DEFAULTS)
    cd, cl = dynamics_backend.sentman_drag_coefficients(velocity, normals, *DEFAULTS)
    for array, shape in ((force, (3,)), (torque, (3,)), (faces, (2, 3)), (cd, (2,)), (cl, (2,))):
        assert isinstance(array, np.ndarray)
        assert array.shape == shape
        assert array.dtype == np.float64
    assert force[2] < 0.0
    assert isinstance(dynamics_backend.sentman_speed_ratio(7600.0, 900.0, 16.0), float)
    assert isinstance(dynamics_backend.sentman_reemission_ratio(7600.0, 300.0, 0.93, 16.0), float)


def test_sentman_bindings_accept_no_panels(dynamics_backend: Any) -> None:
    empty = np.zeros((0, 3))
    faces = dynamics_backend.sentman_face_forces([0.0, 0.0, 7500.0], 1e-11, empty, np.zeros(0), *DEFAULTS)
    assert faces.shape == (0, 3)
    force = dynamics_backend.sentman_drag_force([0.0, 0.0, 7500.0], [1.0, 0.0, 0.0, 0.0], 1e-11, empty,
                                                np.zeros(0), *DEFAULTS)
    np.testing.assert_array_equal(force, np.zeros(3))


@pytest.mark.parametrize("bad", ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0]))
def test_sentman_bindings_reject_malformed_vectors(dynamics_backend: Any, bad: Any) -> None:
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        dynamics_backend.sentman_drag_force(bad, [1.0, 0.0, 0.0, 0.0], 1e-11, [[0.0, 0.0, 1.0]], [1.0],
                                            *DEFAULTS)
