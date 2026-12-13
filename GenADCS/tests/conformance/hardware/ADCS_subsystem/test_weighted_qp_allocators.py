"""Conformance of allocate_qpw / allocate_qpg in every backend against SciPy.

The reference is ``scipy.optimize.lsq_linear(W M, W tau, bounds, method="bvls")`` on
the weighted problem ``min ||W (M u - tau)||^2, |u| <= u_max`` with
``M = [A_rw  -[B]_x A_mtq]``; SciPy is used only here. The objective value and the
weighted achieved torque ``W M u`` are unique at the optimum and are compared on every
case. A command ``u_i`` is compared only where it is the same over the whole optimal
set (its range from two SciPy ``linprog`` solves over ``{u : W M u = W M u_ref,
|u| <= u_max}`` is zero), because redundant actuator sets have many optimal ``u``,
and within the first-order bias of ``allocate_qp``'s least-effort term.
"""

from __future__ import annotations

from importlib import import_module
import math
from typing import Any

import numpy as np
import pytest
from scipy.optimize import linprog, lsq_linear


def _alloc_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.allocator")


def _pyramid() -> np.ndarray:
    beta = math.radians(54.735610317245346)
    s, c = math.sin(beta), math.cos(beta)
    return np.array([[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]])


def _skew_four() -> np.ndarray:
    a = 1.0 / math.sqrt(3.0)
    return np.array([[1.0, 0.0, 0.0, a], [0.0, 1.0, 0.0, a], [0.0, 0.0, 1.0, a]])


def _columns(a_rw: np.ndarray, a_mtq: np.ndarray, b: np.ndarray) -> np.ndarray:
    cols = [a_rw[:, j] for j in range(a_rw.shape[1])]
    cols += [np.cross(a_mtq[:, j], b) for j in range(a_mtq.shape[1])]
    return np.column_stack(cols)


def _qpw_weight(tau: np.ndarray, w_par: float, w_perp: float) -> np.ndarray:
    t = tau / np.linalg.norm(tau)
    p = np.outer(t, t)
    return math.sqrt(w_par) * p + math.sqrt(w_perp) * (np.eye(3) - p)


def _qpg_weight(omega: np.ndarray, gamma: float) -> np.ndarray:
    om2 = float(omega @ omega)
    if om2 < 1e-12 or abs(gamma) < 1e-15:
        return np.eye(3)
    return np.eye(3) + gamma * np.outer(omega, omega) / om2


_B = np.array([2.1e-5, -1.3e-5, 3.4e-5])

# (name, a_rw, a_mtq, rw_max, mtq_max, tau)
_CASES = [
    ("3rw_inside", np.eye(3), np.zeros((3, 0)), np.full(3, 0.02), np.zeros(0),
     np.array([0.008, -0.006, 0.010])),
    ("3rw_saturated", np.eye(3), np.zeros((3, 0)), np.full(3, 0.02), np.zeros(0),
     np.array([0.08, -0.02, 0.01])),
    ("3rw_3mtq_saturated", np.eye(3), np.eye(3), np.full(3, 0.02), np.full(3, 0.5),
     np.array([0.05, -0.03, 0.02])),
    ("skew4_saturated", _skew_four(), np.zeros((3, 0)), np.full(4, 0.02), np.zeros(0),
     np.array([0.09, 0.05, -0.01])),
    ("1rw_3mtq_underactuated", np.array([[0.0], [0.0], [1.0]]), np.eye(3),
     np.array([0.01]), np.full(3, 1.0), np.array([3e-5, -2e-5, 0.05])),
    ("pyramid_inside", _pyramid(), np.eye(3), np.full(4, 0.02), np.full(3, 0.5),
     np.array([0.008, -0.006, 0.010])),
    ("pyramid_saturated", _pyramid(), np.eye(3), np.full(4, 0.02), np.full(3, 0.5),
     np.array([0.08, -0.05, 0.12])),
]

_QPW_WEIGHTS = [(1.0, 100.0), (1.0, 1.0), (2.0, 30.0)]
_QPG_PARAMS = [
    (np.array([0.03, -0.02, 0.04]), 0.1),
    (np.array([0.0, 0.0, 0.05]), 3.0),
    (np.array([0.01, 0.01, 0.0]), -0.5),
]


def _check_against_scipy(
    w: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    rw_max: np.ndarray,
    mtq_max: np.ndarray,
    tau: np.ndarray,
    u_rw: np.ndarray,
    u_mtq: np.ndarray,
) -> None:
    m = _columns(a_rw, a_mtq, _B)
    u_max = np.concatenate([rw_max, mtq_max])
    wm = w @ m
    wt = w @ tau
    ref = lsq_linear(wm, wt, bounds=(-u_max, u_max), method="bvls", tol=1e-15)
    assert ref.success
    u = np.concatenate([u_rw, u_mtq])
    assert np.all(np.abs(u) <= u_max * (1.0 + 1e-12))
    scale = max(np.linalg.norm(wt), max(np.linalg.norm(wm[:, i]) * u_max[i] for i in range(m.shape[1])))
    f_ref = float(np.sum((wm @ ref.x - wt) ** 2))
    f = float(np.sum((wm @ u - wt) ** 2))
    assert abs(f - f_ref) <= 1e-9 * f_ref + 1e-18 * scale**2
    np.testing.assert_allclose(wm @ u, wm @ ref.x, rtol=0.0, atol=1e-9 * scale)
    # Range of each command over the optimal set, in units of its limit.
    a_eq = wm * u_max / scale
    b_eq = a_eq @ (ref.x / u_max)
    # allocate_qp adds a least-effort term mu ||x||^2, mu = 1e-12, in units of the
    # largest actuator torque (x = u / u_max). To first order it moves a unique
    # command by at most mu |x| / sigma_min^2, sigma_min the smallest nonzero
    # singular value of the normalized weighted matrix; allow twice that.
    a_norm = wm * u_max / max(np.linalg.norm(wm[:, i]) * u_max[i] for i in range(m.shape[1]))
    sv = np.linalg.svd(a_norm, compute_uv=False)
    sigma_min = sv[sv > 1e-12 * sv[0]].min()
    effort_bias = 2.0 * 1e-12 * np.linalg.norm(ref.x / u_max) / sigma_min**2
    for i in range(m.shape[1]):
        c = np.zeros(m.shape[1])
        c[i] = 1.0
        lo = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(-1.0, 1.0), method="highs")
        hi = linprog(-c, A_eq=a_eq, b_eq=b_eq, bounds=(-1.0, 1.0), method="highs")
        assert lo.success and hi.success
        if hi.x[i] - lo.x[i] < 1e-7:
            assert abs(u[i] - ref.x[i]) <= (1e-8 + effort_bias) * u_max[i], (i, u[i], ref.x[i])

@pytest.mark.parametrize("weights", _QPW_WEIGHTS, ids=lambda w: f"w{w[0]}-{w[1]}")
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_allocate_qpw_matches_scipy_weighted_lsq(
    adcs_api: Any, case: tuple, weights: tuple[float, float]
) -> None:
    _, a_rw, a_mtq, rw_max, mtq_max, tau = case
    u_rw, u_mtq = _alloc_module(adcs_api).allocate_qpw(
        tau, a_rw, a_mtq, _B, rw_max, mtq_max, *weights
    )
    _check_against_scipy(
        _qpw_weight(tau, *weights), a_rw, a_mtq, rw_max, mtq_max, tau, u_rw, u_mtq
    )


@pytest.mark.parametrize("params", _QPG_PARAMS, ids=("g0.1", "g3", "g-0.5"))
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_allocate_qpg_matches_scipy_weighted_lsq(
    adcs_api: Any, case: tuple, params: tuple[np.ndarray, float]
) -> None:
    _, a_rw, a_mtq, rw_max, mtq_max, tau = case
    omega, gamma = params
    u_rw, u_mtq = _alloc_module(adcs_api).allocate_qpg(
        tau, a_rw, a_mtq, _B, rw_max, mtq_max, omega, gamma
    )
    _check_against_scipy(
        _qpg_weight(omega, gamma), a_rw, a_mtq, rw_max, mtq_max, tau, u_rw, u_mtq
    )


@pytest.mark.parametrize("scale", [1.0, 1e-32, 1e30])
def test_qpw_common_weight_scale_preserves_saturation(adcs_api: Any, scale: float) -> None:
    # With x at its upper bound, differentiating the weighted squared error
    # for tau=(2, 1, 0) gives (1 + 4 r) y = 3 + 2 r, r = 100.
    u, _ = _alloc_module(adcs_api).allocate_qpw(
        np.array([2.0, 1.0, 0.0]), np.eye(3), np.empty((3, 0)), _B,
        np.ones(3), np.empty(0), scale, 100.0 * scale,
    )
    np.testing.assert_allclose(u, [1.0, 203.0 / 401.0, 0.0], rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("weights", [(1e-300, 1e300), (1e300, 1e-300)])
def test_qpw_rejects_unrepresentable_ratio(adcs_api: Any, weights: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="ratio"):
        adcs_api.QPWAllocator(*weights)
    with pytest.raises(ValueError, match="ratio"):
        _alloc_module(adcs_api).allocate_qpw(
            np.zeros(3), np.eye(3), np.empty((3, 0)), _B, np.ones(3), np.empty(0), *weights
        )


@pytest.mark.parametrize("size", [2, 4])
def test_qpg_requires_three_rates(adcs_api: Any, size: int) -> None:
    # Eigen's fixed-size argument is checked by pybind11 at dispatch.
    with pytest.raises((TypeError, ValueError)):
        _alloc_module(adcs_api).allocate_qpg(
            np.zeros(3), np.eye(3), np.empty((3, 0)), _B, np.ones(3), np.empty(0),
            np.zeros(size), 1.0,
        )


def test_weighted_qp_allocator_classes_conformance(adcs_api: Any) -> None:
    qpw = adcs_api.QPWAllocator()
    assert qpw.kind == 4
    assert (qpw.parallel_weight, qpw.perpendicular_weight) == (1.0, 100.0)
    np.testing.assert_array_equal(qpw.to_params(), [100.0])
    qpg = adcs_api.QPGAllocator(0.1)
    assert qpg.kind == 5
    assert qpg.gamma == 0.1
    np.testing.assert_array_equal(qpg.to_params(), [0.1])
    with pytest.raises(ValueError):
        adcs_api.QPWAllocator(parallel_weight=0.0)
    with pytest.raises(ValueError):
        adcs_api.QPGAllocator(math.nan)


@pytest.mark.parametrize("tau", [np.array([1e-4, -2e-4, 3e-4]), np.zeros(3)], ids=("tau", "zero"))
@pytest.mark.parametrize("name", ["allocate_qpw", "allocate_qpg"])
def test_weighted_qp_allocators_reject_mismatched_sizes_conformance(
    adcs_api: Any, name: str, tau: np.ndarray
) -> None:
    allocate = getattr(_alloc_module(adcs_api), name)
    extra = (1.0, 100.0) if name == "allocate_qpw" else (np.array([0.0, 0.0, 0.1]), 0.5)
    a = np.eye(3)
    rw_max = np.full(3, 1e-3)
    mtq_max = np.full(3, 0.2)
    a_2x3 = np.eye(3)[:2].copy()
    cases = (
        ((a, a, rw_max[:1].copy(), mtq_max), "rw_max_torque"),
        ((a, a, rw_max, np.zeros(0)), "mtq_max_dipole"),
        ((a_2x3, a, rw_max, mtq_max), "a_rw"),
        ((a, a_2x3, rw_max, mtq_max), "a_mtq"),
    )
    for (a_rw, a_mtq, rw, mtq), arg in cases:
        with pytest.raises(ValueError, match=arg):
            allocate(tau, a_rw, a_mtq, _B, rw, mtq, *extra)


def test_qpg_singular_projection_ignores_parallel_torque(adcs_api: Any) -> None:
    allocate = _alloc_module(adcs_api).allocate_qpg
    omega = np.array([0.01, 0.02, 0.03])
    wheel = (omega / np.linalg.norm(omega)).reshape(3, 1)
    empty = np.empty((3, 0))
    for sign in (1.0, -1.0):
        u, _ = allocate(
            np.array([1e-7, 0.0, 0.0]), sign * wheel, empty, np.zeros(3),
            np.array([0.01]), np.empty(0), omega, -1.0,
        )
        assert u[0] == 0.0

    # x cross (0, 3, -2) is parallel to (0, 2, 3), so this coil is also null.
    x = np.array([1.0, 0.0, 0.0])
    _, m = allocate(
        np.array([0.0, 1e-9, -1e-9]), empty, x[:, None], np.array([0.0, 3e-5, -2e-5]),
        np.empty(0), np.ones(1), np.array([0.0, 0.02, 0.03]), -1.0,
    )
    assert m[0] == 0.0

    # A parallel request has no weighted component, even at large scale.
    u, _ = allocate(
        1e7 * omega, np.eye(3), empty, np.zeros(3), np.ones(3), np.empty(0), omega, -1.0,
    )
    np.testing.assert_array_equal(u, np.zeros(3))


def test_qpg_singular_projection_keeps_transverse_authority(adcs_api: Any) -> None:
    allocate = _alloc_module(adcs_api).allocate_qpg
    x = np.array([1.0, 0.0, 0.0])
    empty = np.empty((3, 0))
    # A 1e-10 transverse component provides 4e-13 N m at 0.004 N m.
    u, _ = allocate(
        np.array([0.0, 4e-13, 0.0]), np.array([[1.0], [1e-10], [0.0]]), empty,
        np.zeros(3), np.array([0.01]), np.empty(0), x, -1.0,
    )
    assert u[0] == pytest.approx(0.004, abs=1e-12)
    # A tiny magnetic field gives a tiny but fully transverse torque.
    _, m = allocate(
        np.array([0.0, 2.5e-13, 0.0]), empty, x[:, None], np.array([0.0, 0.0, -1e-12]),
        np.empty(0), np.ones(1), x, -1.0,
    )
    assert m[0] == pytest.approx(0.25, abs=1e-10)
    # Nearby nonsingular settings retain the parallel component.
    u, _ = allocate(
        0.004 * x, x[:, None], empty, np.zeros(3), np.array([0.01]), np.empty(0),
        x, -1.0 + 1e-10,
    )
    assert u[0] == pytest.approx(0.004, abs=1e-12)
