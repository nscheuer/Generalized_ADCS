"""Differential tests for ADCS goals across Python, C++, and Rust backends."""

from __future__ import annotations

from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
import pytest

from GenADCS.backends.python.environment.ephemeris.de421 import DE421
from GenADCS.backends.python.helpers.math.frames.conversions import ecef_to_gcrf_matrix


class _GoalRuntime(NamedTuple):
    mu: float
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray


@pytest.fixture(scope="module")
def goal_backends() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("python", "cpp", "rust"):
        try:
            result[name] = import_module(
                f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals"
            )
        except ImportError as exc:
            pytest.fail(f"build {name} ADCS subsystem goals before differential tests: {exc}")
    return result


@pytest.fixture(scope="module")
def goal_runtime() -> _GoalRuntime:
    ephemeris = DE421()
    ephemeris.position(0, 2451545.0)
    return _GoalRuntime(
        mu=3.986004418e14,
        ephemeris_segments=np.ascontiguousarray(ephemeris._segments),
        ephemeris_times=np.ascontiguousarray(ephemeris._times),
        ephemeris_data=np.ascontiguousarray(ephemeris._data),
    )


@pytest.fixture(scope="module")
def orbital_state() -> np.ndarray:
    return np.array(
        [
            1.0, 0.0, 0.0, 0.0,
            0.01, -0.02, 0.03,
            6878137.0, 120000.0, -45000.0,
            -120.0, 7450.0, 1500.0,
        ],
        dtype=np.float64,
    )


def _assert_quat_close(q_a: np.ndarray, q_b: np.ndarray, atol: float = 1e-11) -> None:
    assert q_a.shape == (4,)
    assert q_b.shape == (4,)
    assert abs(np.linalg.norm(q_a) - 1.0) < 1e-12
    assert abs(np.linalg.norm(q_b) - 1.0) < 1e-12
    assert np.allclose(q_a, q_b, atol=atol) or np.allclose(q_a, -q_b, atol=atol)


def test_goal_exports_and_aliases(goal_backends: dict[str, Any]) -> None:
    expected = [
        ("NoGoal", "nogoal"),
        ("QuaternionGoal", "quaterniongoal"),
        ("VectorGoal", "vectorgoal"),
        ("TwoVectorGoal", "twovectorgoal"),
        ("AngularRateGoal", "angularrategoal"),
        ("NadirGoal", "nadirgoal"),
        ("ZenithGoal", "zenithgoal"),
        ("AlongTrackGoal", "alongtrackgoal"),
        ("CrossTrackGoal", "crosstrackgoal"),
        ("VelocityGoal", "velocitygoal"),
        ("CoordinateGoal", "coordinategoal"),
        ("SunGoal", "sungoal"),
        ("CoordinateFMCGoal", "coordinatefmcgoal"),
    ]
    for name, mod in goal_backends.items():
        for cls_name, alias in expected:
            assert hasattr(mod, cls_name), f"{name} missing {cls_name}"
            assert hasattr(mod, alias), f"{name} missing {alias}"
            assert getattr(mod, cls_name) is getattr(mod, alias)


def test_basic_goals_differential(
    goal_backends: dict[str, Any],
    goal_runtime: SimpleNamespace,
    orbital_state: np.ndarray,
) -> None:
    epoch_jd = 2460000.5
    py_mod = goal_backends["python"]

    for name, mod in goal_backends.items():
        if name == "python":
            continue

        # NoGoal
        q_ref, w_ref = py_mod.NoGoal().reference(orbital_state, epoch_jd, goal_runtime)
        q_cur, w_cur = mod.NoGoal().reference(orbital_state, epoch_jd, goal_runtime)
        assert q_ref is None and w_ref is None
        assert q_cur is None and w_cur is None

        # QuaternionGoal
        q_in = np.array([2.0, -1.0, 0.5, 0.25])
        w_in = np.array([0.01, -0.02, 0.03])
        q_ref, w_ref = py_mod.QuaternionGoal(q_in, w_in).reference(orbital_state, epoch_jd, goal_runtime)
        q_cur, w_cur = mod.QuaternionGoal(q_in, w_in)(orbital_state, epoch_jd, goal_runtime)
        _assert_quat_close(q_cur, q_ref)
        assert np.allclose(w_cur, w_ref, atol=1e-12)

        # AngularRateGoal
        q_ref, w_ref = py_mod.AngularRateGoal(w_in).reference(orbital_state, epoch_jd, goal_runtime)
        q_cur, w_cur = mod.AngularRateGoal(w_in).reference(orbital_state, epoch_jd, goal_runtime)
        assert q_ref is None and q_cur is None
        assert np.allclose(w_cur, w_ref, atol=1e-12)

        # VectorGoal (default: constrain_roll=False)
        q_free_ref, w_free_ref = py_mod.VectorGoal(
            (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        ).reference(orbital_state, epoch_jd, goal_runtime)
        q_free_cur, w_free_cur = mod.VectorGoal(
            (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        ).reference(orbital_state, epoch_jd, goal_runtime)
        _assert_quat_close(q_free_cur, q_free_ref)
        assert np.allclose(w_free_cur, w_free_ref, atol=1e-12)

        # VectorGoal (constrain_roll=True)
        q_ref, w_ref = py_mod.VectorGoal(
            (0.0, 1.0, 2.0), (0.0, 0.0, 1.0),
            inertial_roll=(1.0, 0.0, 0.0), body_roll=(0.0, 1.0, 0.0),
            constrain_roll=True,
        ).reference(orbital_state, epoch_jd, goal_runtime)
        q_cur, w_cur = mod.VectorGoal(
            (0.0, 1.0, 2.0), (0.0, 0.0, 1.0),
            inertial_roll=(1.0, 0.0, 0.0), body_roll=(0.0, 1.0, 0.0),
            constrain_roll=True,
        ).reference(orbital_state, epoch_jd, goal_runtime)
        _assert_quat_close(q_cur, q_ref)
        assert np.allclose(w_cur, w_ref, atol=1e-12)

        # TwoVectorGoal
        iv = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        bv = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        q_ref, w_ref = py_mod.TwoVectorGoal(iv, bv).reference(orbital_state, epoch_jd, goal_runtime)
        q_cur, w_cur = mod.TwoVectorGoal(iv, bv).reference(orbital_state, epoch_jd, goal_runtime)
        _assert_quat_close(q_cur, q_ref)
        assert np.allclose(w_cur, w_ref, atol=1e-12)


@pytest.mark.parametrize("constrain_roll", [False, True])
@pytest.mark.parametrize(
    "goal_name",
    ["NadirGoal", "ZenithGoal", "AlongTrackGoal", "CrossTrackGoal", "VelocityGoal", "SunGoal"],
)
def test_orbit_goals_differential(
    goal_name: str,
    constrain_roll: bool,
    goal_backends: dict[str, Any],
    goal_runtime: SimpleNamespace,
    orbital_state: np.ndarray,
) -> None:
    epoch_jd = 2460000.5
    q_py, w_py = getattr(goal_backends["python"], goal_name)(
        constrain_roll=constrain_roll
    ).reference(orbital_state, epoch_jd, goal_runtime)
    if not constrain_roll:
        # Unconstrained roll has zero angular-rate component along body +Z.
        assert abs(w_py[2]) < 1e-12
    for name in ("cpp", "rust"):
        q_cur, w_cur = getattr(goal_backends[name], goal_name)(
            constrain_roll=constrain_roll
        ).reference(orbital_state, epoch_jd, goal_runtime)
        _assert_quat_close(q_cur, q_py, atol=1e-10)
        assert np.allclose(w_cur, w_py, atol=1e-10)


def test_coordinate_goals_differential(
    goal_backends: dict[str, Any],
    goal_runtime: SimpleNamespace,
    orbital_state: np.ndarray,
) -> None:
    epoch_jd = 2460000.5
    py_mod = goal_backends["python"]

    q_coord_py, w_coord_py = py_mod.CoordinateGoal(47.3769, 8.5417, 0.4, constrain_roll=True).reference(
        orbital_state, epoch_jd, goal_runtime
    )
    # Target 3 deg of latitude from the sub-satellite point: inside the pass.
    position_ecef = ecef_to_gcrf_matrix(epoch_jd, epoch_jd).T @ orbital_state[7:10]
    sub_lat = float(np.rad2deg(np.arcsin(position_ecef[2] / np.linalg.norm(position_ecef))))
    sub_lon = float(np.rad2deg(np.arctan2(position_ecef[1], position_ecef[0])))
    fmc_args = (
        (sub_lat + 3.0, sub_lon, 0.4, 3),
        (sub_lat + 3.0, sub_lon, 0.4, 7.5, 60.0),
        (47.3769, 8.5417, 0.4, 3),
    )
    fmc_py = [
        py_mod.CoordinateFMCGoal(*args, constrain_roll=True).reference(orbital_state, epoch_jd, goal_runtime)
        for args in fmc_args
    ]
    q_nadir, _ = py_mod.NadirGoal(constrain_roll=True).reference(
        orbital_state, epoch_jd, goal_runtime
    )
    in_pass = [
        not (np.allclose(q, q_nadir, atol=1e-6) or np.allclose(q, -q_nadir, atol=1e-6))
        for q, _ in fmc_py
    ]
    assert in_pass[:2] == [True, True]

    for name in ("cpp", "rust"):
        mod = goal_backends[name]
        q_coord, w_coord = mod.CoordinateGoal(47.3769, 8.5417, 0.4, constrain_roll=True).reference(
            orbital_state, epoch_jd, goal_runtime
        )
        _assert_quat_close(q_coord, q_coord_py, atol=1e-10)
        assert np.allclose(w_coord, w_coord_py, atol=1e-10)

        for args, (q_fmc_py, w_fmc_py) in zip(fmc_args, fmc_py):
            q_fmc, w_fmc = mod.CoordinateFMCGoal(*args, constrain_roll=True).reference(
                orbital_state, epoch_jd, goal_runtime
            )
            _assert_quat_close(q_fmc, q_fmc_py, atol=1e-10)
            assert np.allclose(w_fmc, w_fmc_py, atol=1e-10)


def test_goal_validation_errors(goal_backends: dict[str, Any]) -> None:
    for name, mod in goal_backends.items():
        with pytest.raises((ValueError, TypeError)):
            mod.CoordinateFMCGoal(0.0, 0.0, 0.0, True)
        with pytest.raises(ValueError):
            mod.CoordinateFMCGoal(0.0, 0.0, 0.0, 0.5)
        with pytest.raises(ValueError):
            mod.CoordinateFMCGoal(0.0, 0.0, 0.0, 2.0, 90.0)
        with pytest.raises(ValueError):
            mod.CoordinateGoal(95.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            mod.VectorGoal((1.0, 0.0, 0.0), inertial_roll=(2.0, 0.0, 0.0))
        with pytest.raises(ValueError):
            mod.QuaternionGoal((0.0, 0.0, 0.0, 0.0))
        with pytest.raises(ValueError):
            mod.NadirGoal(boresight=(0.0, 0.0, 0.0))


def test_orbit_goals_boresight_override(
    goal_backends: dict[str, Any],
    goal_runtime: SimpleNamespace,
    orbital_state: np.ndarray,
) -> None:
    epoch_jd = 2460000.5
    boresight = [1.0, 2.0, -0.5]
    b_hat = np.asarray(boresight, dtype=float)
    b_hat /= np.linalg.norm(b_hat)

    py_mod = goal_backends["python"]
    q_py, w_py = py_mod.NadirGoal(boresight=boresight).reference(
        orbital_state, epoch_jd, goal_runtime
    )
    q_sun_py, w_sun_py = py_mod.SunGoal(boresight=[0.0, 1.0, 0.0]).reference(
        orbital_state, epoch_jd, goal_runtime
    )

    # Check that body_to_inertial^T * (-r_hat) == b_hat (DCM * (-r_hat) == b_hat)
    w, x, y, z = q_py
    dcm_py = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
    ])
    r_hat = orbital_state[7:10] / np.linalg.norm(orbital_state[7:10])
    assert np.allclose(dcm_py.T @ (-r_hat), b_hat, atol=1e-12)

    for name in ("cpp", "rust"):
        mod = goal_backends[name]
        q_cur, w_cur = mod.NadirGoal(boresight=boresight).reference(
            orbital_state, epoch_jd, goal_runtime
        )
        _assert_quat_close(q_cur, q_py, atol=1e-10)
        assert np.allclose(w_cur, w_py, atol=1e-10)

        q_sun, w_sun = mod.SunGoal(boresight=[0.0, 1.0, 0.0]).reference(
            orbital_state, epoch_jd, goal_runtime
        )
        _assert_quat_close(q_sun, q_sun_py, atol=1e-10)
        assert np.allclose(w_sun, w_sun_py, atol=1e-10)
