"""AttitudeEKF diagnostics and full covariance recorded together by ``simulate()``.

The scenario has one gyroscope aligned with the body axes, so every filter
update is linear in the rate and has a closed form in the recorded data:

* innovation at tick k: gyro reading minus the previous estimated rate (the
  EKF models a constant rate between ticks);
* innovation covariance: ``S = P_ww + R``, where the rate block ``P_ww`` grows
  by ``acceleration_psd * dt`` between ticks and shrinks to
  ``P_ww - P_ww S^-1 P_ww`` at each update;
* NIS: ``innovation^T S^-1 innovation``.

Expected values come from that recursion in NumPy, started from the configured
prior. No estimator code is used to build them.
"""

import numpy as np
import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.helpers.input_output.resultsformat import ResultsFormat
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.solver import (
    AttitudeSolver,
    CoupledSolver,
    OrbitalSolver,
    Solver,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DT = 0.5
EVERY = 2  # sensor and filter period in solver steps
TF = 20.0
GYRO_COVARIANCE = np.diag([1e-6, 4e-6, 9e-6])  # (rad/s)^2
ACCELERATION_PSD = np.diag([1e-7, 2e-7, 3e-7])
PRIOR_RATE = np.array([0.05, -0.02, 0.03])  # rad/s, away from the true rate
PRIOR_RATE_COVARIANCE = np.diag([1e-3, 2e-3, 3e-3])


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=TF, progress=False)


def _run(name: str, covariance: bool) -> dict[str, np.ndarray]:
    prior = np.zeros((7, 7))
    prior[1:4, 1:4] = 1e-2 * np.eye(3)  # tangent to the identity quaternion
    prior[4:, 4:] = PRIOR_RATE_COVARIANCE
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_COVARIANCE, np.zeros(3))
    satellite = Satellite(
        # Spherical inertia: the filter now propagates the rate with Euler's
        # equations, and only a spherical body keeps it constant between ticks
        # (zero gyroscopic term and zero rate Jacobian), as the closed form needs.
        SatelliteGeometry(4.0, 0.04 * np.eye(3), []),
        ADCSSubsystem(
            sensors=[gyro],
            estimator=AttitudeEKF(IDENTITY, PRIOR_RATE, prior, ACCELERATION_PSD),
            N=EVERY,
        ),
    )
    state = State(
        AttitudeState(IDENTITY, (0.01, -0.015, 0.02)),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
    )
    return simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(name),
        seed=5,
        resultsformat=ResultsFormat(
            N=EVERY,
            gyroscope_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=covariance,
            estimated_attitude_covariance=True,
            estimated_rate_covariance=True,
            measurement_innovation=True,
            measurement_innovation_covariance=True,
            normalized_innovation_squared=True,
        ),
    ).satellites["sat_000"].fields


def _reference(
    readings: np.ndarray, rates: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Innovation, S, NIS and updated rate covariance at every tick."""
    innovation = readings - np.vstack([PRIOR_RATE, rates[:-1]])
    p_ww = PRIOR_RATE_COVARIANCE.copy()
    s_all, nis, p_all = [], [], []
    for k, residual in enumerate(innovation):
        if k:
            p_ww = p_ww + ACCELERATION_PSD * (DT * EVERY)
        s = p_ww + GYRO_COVARIANCE
        s_all.append(s)
        nis.append(residual @ np.linalg.solve(s, residual))
        p_ww = p_ww - p_ww @ np.linalg.solve(s, p_ww)
        p_all.append(p_ww)
    return innovation, np.array(s_all), np.array(nis), np.array(p_all)


@pytest.mark.parametrize("name", ("rk4", "dop853", "split"))
def test_ekf_diagnostics_survive_recording_the_covariance(name: str) -> None:
    fields = _run(name, covariance=True)
    rows = int(round(TF / (DT * EVERY))) + 1
    innovation, s, nis, p_ww = _reference(
        fields["gyroscope_reading"], fields["estimated_rate"]
    )
    assert innovation.shape == (rows, 3)
    # The prior rate is wrong by 0.04 rad/s about x, far above the gyro noise
    # and more than one prior sigma, so a wrong column cannot pass by being small.
    assert np.abs(innovation[0]).max() > 0.03
    assert nis[0] > 1.0

    np.testing.assert_allclose(
        fields["measurement_innovation"], innovation, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        fields["measurement_innovation_covariance"].reshape(rows, 3, 3),
        s,
        rtol=1e-8,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        fields["normalized_innovation_squared"][:, 0], nis, rtol=1e-7, atol=1e-9
    )

    # The covariance is recorded in full: 49 finite entries per row, symmetric,
    # with the rate block from the recursion above and no variance along the
    # estimated quaternion (the filter keeps it in the tangent space).
    assert fields["estimated_covariance"].shape == (rows, 49)
    covariance = fields["estimated_covariance"].reshape(rows, 7, 7)
    assert np.all(np.isfinite(covariance))
    np.testing.assert_allclose(
        covariance, covariance.transpose(0, 2, 1), rtol=0.0, atol=1e-18
    )
    np.testing.assert_allclose(covariance[:, 4:, 4:], p_ww, rtol=1e-8, atol=1e-14)
    q = fields["estimated_attitude"]
    np.testing.assert_allclose(
        np.einsum("kij,kj->ki", covariance[:, :4, :4], q), 0.0, atol=1e-14
    )
    # Small-angle attitude covariance is J P_qq J^T with dtheta = 2 (dq q^-1)_vec,
    # so J = 2 [-q_v, q_0 I + [q_v]x]. It is recorded separately.
    jacobian = np.zeros((rows, 3, 4))
    jacobian[:, :, 0] = -2.0 * q[:, 1:]
    jacobian[:, :, 1:] = 2.0 * q[:, :1, None] * np.eye(3)
    jacobian[:, 0, 2], jacobian[:, 0, 3] = -2.0 * q[:, 3], 2.0 * q[:, 2]
    jacobian[:, 1, 1], jacobian[:, 1, 3] = 2.0 * q[:, 3], -2.0 * q[:, 1]
    jacobian[:, 2, 1], jacobian[:, 2, 2] = -2.0 * q[:, 2], 2.0 * q[:, 1]
    np.testing.assert_allclose(
        fields["estimated_attitude_covariance"].reshape(rows, 3, 3),
        jacobian @ covariance[:, :4, :4] @ jacobian.transpose(0, 2, 1),
        rtol=1e-10,
        atol=1e-16,
    )
    np.testing.assert_allclose(
        fields["estimated_rate_covariance"].reshape(rows, 3, 3),
        covariance[:, 4:, 4:],
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("name", ("rk4", "dop853", "split"))
def test_ekf_diagnostics_do_not_depend_on_recording_the_covariance(name: str) -> None:
    with_covariance = _run(name, covariance=True)
    without = _run(name, covariance=False)
    assert "estimated_covariance" not in without
    for field, values in without.items():
        np.testing.assert_array_equal(with_covariance[field], values, err_msg=field)
