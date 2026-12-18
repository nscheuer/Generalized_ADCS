"""Sentman drag in every backend against the independent quadrature reference."""

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS.tests.conformance.dynamics.drag_model.sentman_reference import (
    body_force_torque,
    panel_coefficients,
    rotation_b_from_i,
)

DEFAULTS = (900.0, 300.0, 0.93, 16.0)
NORMALS = np.array([[1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0], [0.48, 0.6, 0.64], [0.0, -0.6, -0.8]])
ARMS = np.array([[0.1, 0.0, 0.0], [0.05, 0.02, 0.1], [0.0, 0.1, -0.05],
                 [-0.1, 0.01, 0.0], [0.2, 0.3, 0.1], [0.0, -0.1, -0.2]])
AREAS = np.array([0.03, 0.02, 0.03, 0.03, 0.1, 0.05])
QUATERNIONS = (
    np.array([1.0, 0.0, 0.0, 0.0]),
    np.array([0.8, 0.1, 0.5, -0.3]) / np.linalg.norm([0.8, 0.1, 0.5, -0.3]),
    np.array([0.2, -0.7, 0.1, 0.68]) / np.linalg.norm([0.2, -0.7, 0.1, 0.68]),
)


@pytest.mark.parametrize("q", QUATERNIONS, ids=("identity", "q1", "q2"))
@pytest.mark.parametrize("parameters", (DEFAULTS, (1500.0, 0.0, 1.0, 16.0), (600.0, 400.0, 0.5, 28.0)))
def test_force_and_torque_match_reference(dynamics_api: Any, q: np.ndarray, parameters: tuple) -> None:
    velocity_i = np.array([1200.0, -7300.0, 1800.0])
    force_b, torque = body_force_torque(rotation_b_from_i(q) @ velocity_i, 2e-12, NORMALS, ARMS, AREAS, *parameters)
    force = dynamics_api.sentman_drag_force(velocity_i, q, 2e-12, NORMALS, AREAS, *parameters)
    actual_torque = dynamics_api.sentman_drag_torque(velocity_i, q, 2e-12, NORMALS, ARMS, AREAS, *parameters)
    np.testing.assert_allclose(force, rotation_b_from_i(q).T @ force_b, rtol=1e-11, atol=1e-11 * np.linalg.norm(force_b))
    np.testing.assert_allclose(actual_torque, torque, rtol=1e-11, atol=1e-11 * np.linalg.norm(torque))


@pytest.mark.parametrize("angle", (0.0, 20.0, 45.0, 70.0, 89.0, 90.0, 95.0, 110.0))
def test_coefficients_match_reference(dynamics_api: Any, angle: float) -> None:
    a = math.radians(angle)
    velocity_b = 7600.0 * np.array([math.sin(a), 0.0, math.cos(a)])
    normal = np.array([[0.0, 0.0, 1.0]])
    cd, cl = dynamics_api.sentman_drag_coefficients(velocity_b, normal, *DEFAULTS)
    ref_cd, ref_cl = panel_coefficients(velocity_b, normal[0], *DEFAULTS)
    assert cd[0] == pytest.approx(ref_cd, rel=1e-11, abs=1e-15)
    assert cl[0] == pytest.approx(ref_cl, rel=1e-11, abs=1e-15)


def test_face_forces_sum_to_force_and_torque(dynamics_api: Any) -> None:
    velocity_b = np.array([7000.0, 2500.0, -1500.0])
    faces = dynamics_api.sentman_face_forces(velocity_b, 3e-12, NORMALS, AREAS, *DEFAULTS)
    assert faces.shape == (6, 3)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        dynamics_api.sentman_drag_force(velocity_b, identity, 3e-12, NORMALS, AREAS, *DEFAULTS),
        faces.sum(axis=0), rtol=1e-14)
    np.testing.assert_allclose(
        dynamics_api.sentman_drag_torque(velocity_b, identity, 3e-12, NORMALS, ARMS, AREAS, *DEFAULTS),
        np.cross(ARMS, faces).sum(axis=0), rtol=1e-13)


def test_centred_cube_has_no_torque(dynamics_api: Any) -> None:
    normals = np.vstack([np.eye(3), -np.eye(3)])
    arms = 0.05 * normals
    areas = np.full(6, 0.01)
    q = QUATERNIONS[1]
    velocity = np.array([1000.0, 7000.0, -2000.0])
    torque = dynamics_api.sentman_drag_torque(velocity, q, 1e-11, normals, arms, areas, *DEFAULTS)
    force = dynamics_api.sentman_drag_force(velocity, q, 1e-11, normals, areas, *DEFAULTS)
    assert np.linalg.norm(torque) < 1e-15 * np.linalg.norm(force)


def test_model_classes(dynamics_api: Any) -> None:
    panel = SimpleNamespace(orientation=np.zeros(3), position=np.array([0.1, 0.0, 0.0]),
                            dimensions=np.array([0.2, 0.5]), eta_s=0.0, eta_d=0.0, eta_a=1.0, cd=2.2)
    geometry = SimpleNamespace(panels=[panel], center_of_mass=np.zeros(3))
    environment = SimpleNamespace(atmosphere=SimpleNamespace(density=lambda *_: 1e-11,
                                                              velocity=lambda *_: np.zeros(3)))
    force_model = dynamics_api.SentmanDragForceModel(geometry)
    torque_model = dynamics_api.SentmanDragTorqueModel(geometry, 1200.0, 250.0, 0.8, 14.0)
    assert (force_model.gas_temperature, force_model.wall_temperature,
            force_model.accommodation, force_model.molecular_mass_amu) == DEFAULTS
    assert force_model.speed_ratio(7600.0) == pytest.approx(
        7600.0 / math.sqrt(2 * 1.380649e-23 * 900.0 / (16 * 1.66053906660e-27)), rel=1e-15)
    assert torque_model.reemission_ratio(7600.0) == pytest.approx(
        math.sqrt(0.5 * (1 + 0.8 * (4 * 1.380649e-23 * 250.0 / (14 * 1.66053906660e-27 * 7600.0**2) - 1))), rel=1e-15)
    velocity = np.array([0.0, 3000.0, 7000.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    ref_force, ref_torque = body_force_torque(velocity, 1e-11, [[0.0, 0.0, 1.0]], [[0.1, 0.0, 0.0]], [0.1],
                                              1200.0, 250.0, 0.8, 14.0)
    np.testing.assert_allclose(torque_model.evaluate(np.zeros(3), velocity, q, 2451545.0, environment),
                               ref_torque, rtol=1e-11)
    cd, cl = torque_model.face_coefficients(velocity)
    assert cd.shape == cl.shape == (1,)
    np.testing.assert_allclose(torque_model.face_forces(velocity, 1e-11)[0], ref_force, rtol=1e-11)
    assert force_model.evaluate(np.zeros(3), velocity, q, 2451545.0, environment)[2] < 0.0


@pytest.mark.parametrize("bad", ((900.0, 300.0, 1.5, 16.0), (0.0, 300.0, 0.9, 16.0),
                                 (900.0, -1.0, 0.9, 16.0), (900.0, 300.0, 0.9, 0.0),
                                 (float("nan"), 300.0, 0.9, 16.0)))
def test_invalid_parameters_are_rejected(dynamics_api: Any, bad: tuple) -> None:
    with pytest.raises(ValueError):
        dynamics_api.validate_sentman_parameters(*bad)
    with pytest.raises(ValueError):
        dynamics_api.sentman_drag_coefficients(np.array([0.0, 0.0, 7600.0]), np.array([[0.0, 0.0, 1.0]]), *bad)
    assert dynamics_api.validate_sentman_parameters(*DEFAULTS) == DEFAULTS


def test_mismatched_panels_are_rejected(dynamics_api: Any) -> None:
    with pytest.raises(ValueError, match="panel arrays must have matching row counts"):
        dynamics_api.sentman_drag_force(np.array([0.0, 0.0, 7600.0]), np.array([1.0, 0.0, 0.0, 0.0]), 1e-11,
                                        NORMALS, AREAS[:2], *DEFAULTS)
    with pytest.raises(ValueError, match="panel arrays must have matching row counts"):
        dynamics_api.sentman_drag_torque(np.array([0.0, 0.0, 7600.0]), np.array([1.0, 0.0, 0.0, 0.0]), 1e-11,
                                         NORMALS, ARMS[:2], AREAS, *DEFAULTS)


@pytest.mark.parametrize(
    "speed", (0.0, -1.0, math.nan, math.inf), ids=("zero", "negative", "nan", "inf")
)
def test_reemission_ratio_rejects_invalid_speed(dynamics_api: Any, speed: float) -> None:
    # The C++ and Rust bindings surface their errors as ValueError too.
    with pytest.raises(ValueError, match="speed must be positive and finite"):
        dynamics_api.sentman_reemission_ratio(speed, 300.0, 0.93, 16.0)
