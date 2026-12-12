"""A bounded null-space solution must survive individual wheel limits."""

from importlib import import_module

import numpy as np
import pytest


def _allocate(adcs_api, axes, target, limits, bias):
    allocate = import_module(
        adcs_api.__name__ + ".controllers.allocator"
    ).allocate_linfinity
    pinv = np.ascontiguousarray(np.linalg.pinv(axes))
    basis = np.ascontiguousarray(
        np.linalg.svd(axes)[2][np.linalg.matrix_rank(axes) :].T
    )
    result = np.asarray(allocate(target, pinv, basis, basis @ basis.T, bias, limits))
    assert np.isfinite(result).all()
    assert np.all(np.abs(result) <= limits + 1e-14)
    return result


@pytest.mark.parametrize("bias", [0.0, 0.003])
def test_feasible_five_wheel_torque(adcs_api, bias):
    axes = np.array(
        [
            [1.0, 0.0, 0.0, 0.5, -0.5],
            [0.0, 1.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 1.0, 2**-0.5, 2**-0.5],
        ]
    )
    witness = np.array([1.0, 1.0, -1.0, 1.0, -1.0]) * 1e-3
    target = axes @ witness
    result = _allocate(adcs_api, axes, target, np.full(5, 0.001002), np.full(5, bias))
    np.testing.assert_allclose(axes @ result, target, rtol=0, atol=1e-12)
    if bias == 0.0:
        # The x equation requires a peak of at least 1 mN m.
        np.testing.assert_allclose(np.max(np.abs(result)), 1e-3, rtol=0, atol=1e-12)


@pytest.mark.parametrize("first_limit", [0.0, 0.2])
@pytest.mark.parametrize("rank", [2, 3])
def test_parallel_wheels_can_share_unequal_limits(adcs_api, first_limit, rank):
    axes = np.column_stack((np.eye(3)[:, :rank], [1.0, 0.0, 0.0]))
    limits = np.ones(rank + 1)
    limits[0] = first_limit
    target = np.array([1.0, 0.25, 0.0])
    result = _allocate(adcs_api, axes, target, limits, np.zeros(rank + 1))
    np.testing.assert_allclose(axes @ result, target, rtol=0, atol=1e-12)


def test_infeasible_torque_keeps_saturation_behavior(adcs_api):
    axes = np.column_stack((np.eye(3), [1.0, 0.0, 0.0]))
    result = _allocate(
        adcs_api, axes, np.array([4.0, 0.25, 0.0]), np.ones(4), np.zeros(4)
    )
    np.testing.assert_allclose(result, [1.0, 0.25, 0.0, 1.0], rtol=0, atol=1e-12)
