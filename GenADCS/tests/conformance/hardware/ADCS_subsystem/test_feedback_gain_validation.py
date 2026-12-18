"""Finite controller gains retain their sign, magnitude and axis coupling."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

LAWS = ("QuaternionPD", "MRPFeedbackLinearized", "Lovera", "Wisniewski", "WisniewskiPD")
# The sliding-mode Wisniewski names its two gains lambda_s and lambda_q.
GAINS = {"Wisniewski": ("lambda_s", "lambda_q")}


def _gains(law: str) -> tuple[str, str]:
    return GAINS.get(law, ("kp", "kd"))


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_damping_accepts_rotated_null_direction(adcs_api: Any, law: str, scale: float) -> None:
    # Orthogonal u and v give eigenvalues scale, scale/2 and zero.
    u = np.array([2.0, 3.0, 4.0])
    v = np.array([1.0, -2.0, 1.0])
    kd = scale * (np.outer(u, u) / 29.0 + np.outer(v, v) / 12.0)
    controller = getattr(adcs_api, law)(np.eye(3), kd)
    np.testing.assert_array_equal(getattr(controller, _gains(law)[1]), kd)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_gains_preserve_directed_coupling(adcs_api: Any, law: str, scale: float) -> None:
    kp = scale * np.array([[0, -1, 0], [2, 0, 0], [0, 0, 0]])
    kd = scale * np.array([[1, 0, 0], [0, 0, 3], [0, 2, -1]])
    controller = getattr(adcs_api, law)(kp, kd)
    first, second = _gains(law)
    np.testing.assert_array_equal(getattr(controller, first), kp)
    np.testing.assert_array_equal(getattr(controller, second), kd)


@pytest.mark.parametrize("law", LAWS)
def test_signed_scalars_and_strided_gain_vectors(adcs_api: Any, law: str) -> None:
    make = getattr(adcs_api, law)
    vector = np.array([-1.0, 8.0, 0.0, 8.0, 2.0])[::2]
    for controller, kp, kd in (
        (make(0.0, vector), np.zeros((3, 3)), np.diag(vector)),
        (make(vector, -0.5), np.diag(vector), -0.5 * np.eye(3)),
    ):
        # Python magnetic controllers keep the original inputs until preparation.
        actual = (
            controller.to_matrices()
            if hasattr(controller, "to_matrices")
            else (
                getattr(controller, _gains(law)[0]),
                getattr(controller, _gains(law)[1]),
            )
        )
        np.testing.assert_array_equal(actual[0], kp)
        np.testing.assert_array_equal(actual[1], kd)


@pytest.mark.parametrize("law", LAWS)
def test_gain_shape_and_finiteness(adcs_api: Any, law: str) -> None:
    make = getattr(adcs_api, law)
    bad_matrix = np.eye(3)
    bad_matrix[0, 2] = -np.inf
    for invalid in (
        np.nan,
        [1, np.inf, 2],
        bad_matrix,
        [1, 2],
        np.ones((3, 1)),
        np.ones((1, 3)),
        np.eye(4),
    ):
        first, second = _gains(law)
        with pytest.raises(ValueError, match=f"{first} must be"):
            make(invalid, 1.0)
        with pytest.raises(ValueError, match=f"{second} must be"):
            make(1.0, invalid)


def test_directed_cross_axis_torque(adcs_api: Any) -> None:
    """A pure x error drives y through kp and a pure x rate drives z through kd."""
    fb = import_module(f"{adcs_api.__name__}.controllers.feedback")
    kp = np.zeros((3, 3))
    kd = np.zeros((3, 3))
    kp[1, 0] = -3.0
    kd[2, 0] = 2.0
    q = np.array([1.0, 0.0, 0.0, 0.0])
    goal = np.array([0.8, 0.6, 0.0, 0.0])
    w = np.array([0.2, 0.0, 0.0])
    z = np.zeros(3)
    eye = np.eye(3)

    # Unit inertias, no wheel momentum. Quaternion error x = 0.6.
    pd = adcs_api.QuaternionPD(kp, kd)
    tau = fb.quaternion_pd_step(q, w, goal, z, z, z, eye, eye, *pd.to_matrices())
    np.testing.assert_allclose(tau, [0.0, 1.8, -0.4], atol=1e-12, rtol=0)

    # At identity B = I and B_dot w = 0. The MRP error x = 0.6 / 1.8,
    # so the proportional torque on y is -4 (-3) / 3.
    mrp = adcs_api.MRPFeedbackLinearized(kp, kd)
    tau = fb.mrp_feedback_linearized_step(q, w, goal, z, z, z, z, eye, eye, eye, *mrp.to_matrices())
    np.testing.assert_allclose(tau, [0.0, 4.0, -0.4], atol=1e-12, rtol=0)
