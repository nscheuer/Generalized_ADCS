"""Fast differential tests for augmented estimators across propagation methods and backends."""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _make_solver(prop_kind: str):
    if prop_kind == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.5,
        )
    if prop_kind == "rk4":
        return CoupledSolver(CoupledRK4Propagator(0.25), tf=0.5)
    if prop_kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(0.25), tf=0.5)
    raise ValueError(prop_kind)


def _make_state_and_env():
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.03])),
        OrbitalState.from_cartesian([0.0, 0.0, 7e6], [7500.0, 0.0, 0.0], 2451545.0),
    )
    env = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    geom = SatelliteGeometry(10.0, np.diag([1.0, 1.2, 1.5]))
    return state, env, geom


@pytest.mark.parametrize("prop_kind", ["split", "rk4", "dop853"])
@pytest.mark.parametrize(
    "estimator_cls",
    [AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF],
)
def test_augmented_estimators_full_state_and_covariance_differential(
    prop_kind: str,
    estimator_cls: type,
) -> None:
    state, env, geom = _make_state_and_env()
    gyro = Gyroscope(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        np.eye(3) * 1e-16,
        np.array([0.02, -0.01, 0.015]),
        estimate_bias=True,
    )
    mag = Magnetometer(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        1e-3,
        np.eye(3) * 1e-12,
        np.zeros(3),
    )
    st = AutonomousStarTracker(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        np.eye(3) * 1e-16,
        np.zeros(3),
    )
    est = estimator_cls(
        IDENTITY,
        np.array([0.05, -0.04, 0.06]),
        np.eye(21) * 0.05,
        1e-8,
        sensor_bias_psd=1e-9,
        estimate_inertia=True,
        initial_inertia=np.array([1.05, 1.25, 1.45, 0.0, 0.0, 0.0]),
        inertia_psd=1e-9,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.01, -0.01, 0.02]),
        residual_dipole_psd=1e-9,
        estimate_external_torque=True,
        initial_external_torque=np.array([1e-4, -1e-4, 5e-5]),
        external_torque_psd=1e-10,
    )
    sat = Satellite(geom, ADCSSubsystem(sensors=[gyro, mag, st], estimator=est, N=1))
    solver = _make_solver(prop_kind)
    fmt = ResultsFormat(
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_sensor_biases=True,
        estimated_inertia=True,
        estimated_residual_dipole=True,
        estimated_external_torque=True,
    )

    results = {
        backend: simulate(
            sat, env, DynamicsConfig(), state, solver,
            backend=backend, resultsformat=fmt, seed=7,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        ).satellites["sat_000"].fields
        for backend in BACKENDS
    }

    py = results["Python"]
    assert py["estimated_attitude"].shape == (3, 4)
    assert py["estimated_rate"].shape == (3, 3)
    assert py["estimated_covariance"].shape == (3, 21 * 21)
    assert py["estimated_sensor_biases"].shape == (3, 3)
    assert py["estimated_inertia"].shape == (3, 6)
    assert py["estimated_residual_dipole"].shape == (3, 3)
    assert py["estimated_external_torque"].shape == (3, 3)

    for name in (
        "estimated_attitude",
        "estimated_rate",
        "estimated_covariance",
        "estimated_sensor_biases",
        "estimated_inertia",
        "estimated_residual_dipole",
        "estimated_external_torque",
    ):
        assert np.all(np.isfinite(py[name])), f"{name} has non-finite values"

    assert not np.allclose(py["estimated_rate"][-1], [0.05, -0.04, 0.06])
    assert not np.allclose(py["estimated_sensor_biases"][-1], [0.0, 0.0, 0.0])

    for backend in ("C", "Rust"):
        cur = results[backend]
        tol = 1e-6 if backend == "Rust" else 5e-3
        for name in (
            "estimated_attitude",
            "estimated_rate",
            "estimated_covariance",
            "estimated_sensor_biases",
            "estimated_inertia",
            "estimated_residual_dipole",
            "estimated_external_torque",
        ):
            assert cur[name].shape == py[name].shape
            np.testing.assert_allclose(
                cur[name], py[name], rtol=1e-5, atol=tol,
                err_msg=f"{backend} {prop_kind} {estimator_cls.__name__} mismatch in {name}",
            )


@pytest.mark.parametrize("prop_kind", ["split", "rk4", "dop853"])
@pytest.mark.parametrize(
    "n_aug,bias_flag,inertia_flag",
    [
        (0, False, False),
        (3, True, False),
        (6, False, True),
    ],
)
def test_augmented_variable_sized_state_and_covariance_differential(
    prop_kind: str,
    n_aug: int,
    bias_flag: bool,
    inertia_flag: bool,
) -> None:
    state, env, geom = _make_state_and_env()
    gyro = Gyroscope(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        np.eye(3) * 1e-16,
        np.array([0.02, -0.01, 0.015]),
        estimate_bias=bias_flag,
    )
    dim = 6 + n_aug
    est = AugmentedAttitudeMEKF(
        IDENTITY,
        np.array([0.05, -0.04, 0.06]),
        np.eye(dim) * 0.05,
        1e-8,
        estimate_inertia=inertia_flag,
        initial_inertia=np.array([1.0, 1.2, 1.5, 0.0, 0.0, 0.0]) if inertia_flag else None,
    )
    sat = Satellite(geom, ADCSSubsystem(sensors=[gyro], estimator=est, N=1))
    solver = _make_solver(prop_kind)
    fmt = ResultsFormat(
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_sensor_biases=bias_flag,
    )

    if not bias_flag:
        # No standalone run can supply a bias history without an estimated bias.
        for backend in BACKENDS:
            with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
                simulate(
                    sat,
                    env,
                    DynamicsConfig(),
                    state,
                    solver,
                    backend=backend,
                    resultsformat=ResultsFormat(estimated_sensor_biases=True),
                    seed=7,
                )

    results = {
        backend: simulate(
            sat, env, DynamicsConfig(), state, solver,
            backend=backend, resultsformat=fmt, seed=7,
        ).satellites["sat_000"].fields
        for backend in BACKENDS
    }

    py = results["Python"]
    for fields in results.values():
        assert fields["estimated_covariance"].shape == (3, dim * dim)
        if bias_flag:
            assert fields["estimated_sensor_biases"].shape == (3, 3)
            assert np.isfinite(fields["estimated_sensor_biases"]).all()
        else:
            assert "estimated_sensor_biases" not in fields
    for backend in ("C", "Rust"):
        cur = results[backend]
        np.testing.assert_allclose(
            cur["estimated_covariance"],
            py["estimated_covariance"],
            rtol=1e-2,
            atol=1e-4,
            err_msg=f"{backend} {prop_kind} dim={dim} covariance mismatch",
        )
