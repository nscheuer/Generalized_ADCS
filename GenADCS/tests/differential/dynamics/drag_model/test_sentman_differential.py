"""Sentman drag: each backend against the quadrature reference over a sweep.

Every backend is compared with the independent reference, never with another
backend. The sweep covers random attitudes, gas temperatures from 300 K to
2000 K and molecular masses from 4 to 32 amu, so gamma S runs over both signs.
"""

from typing import Any

import numpy as np

from GenADCS.tests.conformance.dynamics.drag_model.sentman_reference import (
    body_force_torque,
    rotation_b_from_i,
)


def test_each_backend_matches_reference_over_random_cases(dynamics_backends: Any) -> None:
    rng = np.random.default_rng(20261208)
    normals = rng.normal(size=(8, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    arms = rng.uniform(-0.3, 0.3, size=(8, 3))
    areas = rng.uniform(0.01, 0.2, size=8)
    for _ in range(12):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        velocity = rng.normal(size=3)
        velocity *= rng.uniform(6500.0, 8000.0) / np.linalg.norm(velocity)
        parameters = (rng.uniform(300.0, 2000.0), rng.uniform(0.0, 500.0),
                      rng.uniform(0.0, 1.0), rng.choice([4.0, 16.0, 28.0, 32.0]))
        force_b, torque = body_force_torque(rotation_b_from_i(q) @ velocity, 1e-12, normals, arms, areas,
                                            *parameters)
        force = rotation_b_from_i(q).T @ force_b
        for name, backend in dynamics_backends.items():
            np.testing.assert_allclose(
                backend.sentman_drag_force(velocity, q, 1e-12, normals, areas, *parameters),
                force, rtol=1e-11, atol=1e-11 * np.linalg.norm(force), err_msg=name)
            np.testing.assert_allclose(
                backend.sentman_drag_torque(velocity, q, 1e-12, normals, arms, areas, *parameters),
                torque, rtol=1e-11, atol=1e-11 * np.linalg.norm(torque), err_msg=name)
