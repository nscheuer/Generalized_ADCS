"""Python BodyFixedForceModel: hand-computed values and input validation."""

import numpy as np
import pytest

from GenADCS.backends.python.dynamics.body_fixed_force_model import (
    BodyFixedForceModel,
    body_fixed_force,
)
from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.python.noise import GaussianWhiteNoise

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def test_offset_point_gives_r_cross_f_about_the_center_of_mass() -> None:
    model = BodyFixedForceModel([1e-3, 0.0, 0.0], point_b=[0.0, 0.1, 0.0])
    force_i, torque_b = model.evaluate(IDENTITY)
    np.testing.assert_array_equal(force_i, [1e-3, 0.0, 0.0])
    np.testing.assert_allclose(torque_b, [0.0, 0.0, -1e-4], rtol=0, atol=1e-20)
    # A center of mass at (0, 0.04, 0) leaves an arm of 0.06 m.
    _, shifted = model.evaluate(IDENTITY, center_of_mass=[0.0, 0.04, 0.0])
    np.testing.assert_allclose(shifted, [0.0, 0.0, -6e-5], rtol=0, atol=1e-20)


def test_force_through_the_center_of_mass_gives_no_torque() -> None:
    _, torque_b = BodyFixedForceModel([1e-3, 2e-3, -1e-3]).evaluate(IDENTITY, [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(torque_b, np.zeros(3))


def test_body_force_is_rotated_to_inertial() -> None:
    # q_b_from_i = [cos 45, 0, 0, sin 45] maps inertial -y onto body +x.
    h = np.sqrt(0.5)
    force_i, _ = BodyFixedForceModel([1.0, 0.0, 0.0]).evaluate([h, 0.0, 0.0, h])
    np.testing.assert_allclose(force_i, [0.0, -1.0, 0.0], atol=1e-15)


def test_force_and_torque_share_one_draw() -> None:
    model = BodyFixedForceModel([1e-3, 0.0, 0.0], [0.0, 0.1, 0.0], GaussianWhiteNoise(1e-4))
    z = standard_normals(np.uint64(5), 11, 0x60000000, 3)
    noisy = np.array([1e-3, 0.0, 0.0]) + 1e-4 * z
    force_i, torque_b = model.evaluate(IDENTITY, seed=5, tick=11)
    np.testing.assert_allclose(force_i, noisy, rtol=0, atol=1e-18)
    np.testing.assert_allclose(torque_b, np.cross([0.0, 0.1, 0.0], noisy), rtol=0, atol=1e-20)
    kernel = body_fixed_force(IDENTITY, model.force_b, np.array([0.0, 0.1, 0.0]), model.noise_factor, 5, 11)
    np.testing.assert_array_equal(kernel[0], force_i)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"force_b": [1.0, 2.0]}, "force_b"),
        ({"force_b": [1.0, 0.0, 0.0], "point_b": [0.0, np.inf, 0.0]}, "point_b"),
    ],
)
def test_invalid_inputs_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        BodyFixedForceModel(**kwargs)
