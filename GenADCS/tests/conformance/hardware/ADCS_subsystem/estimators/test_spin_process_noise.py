"""Angular acceleration noise over a quarter turn of a torque-free sphere."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimator,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)

from ._plain_propagation_scenarios import BACKENDS, IDENTITY, orbit

FILTERS = (
    AttitudeMEKF,
    AttitudeEKF,
    AttitudeSequentialUKF,
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
)


def _quarter_turn_noise(dynamics: bool) -> np.ndarray:
    """One second of unit, isotropic acceleration PSD in left-error coordinates."""
    # A unit rate impulse with s seconds left contributes -s to the angle
    # along the spin axis. Integrating its square gives 1/3 and integrating
    # the impulse itself gives the angle-rate covariance -1/2.
    noise = np.eye(6)
    noise[:3, :3] /= 3
    noise[:3, 3:] = -0.5 * np.eye(3)
    if dynamics:
        # In the xy plane the impulse response is -integral Rz(-w t) dt
        # from 0 to s. Its diagonal is -sin(w s)/w and its upper right
        # entry is -(1-cos(w s))/w. Integrate the response and its Gram
        # matrix from s=0 to 1, with w=pi/2.
        w = np.pi / 2
        noise[:2, :2] = 2 * (1 - 1 / w) / w**2 * np.eye(2)
        noise[:2, 3:5] = np.array([[-1, 1 - w], [w - 1, -1]]) / w**2
    noise[3:, :3] = noise[:3, 3:].T
    return noise


@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
@pytest.mark.parametrize("cls", FILTERS)
@pytest.mark.parametrize("propagation", ["default", "constant_rate"])
def test_spin_process_noise(
    backend: str, cls: type[AttitudeEstimator], propagation: str
) -> None:
    """Both models predict the same spin. Only dynamics rotates the added noise."""
    rate = np.array([0.0, 0.0, np.pi / 2])
    psd = 1e-4
    prior = 1e-14 * np.eye(7 if cls is AttitudeEKF else 6)
    if cls is AttitudeEKF:
        prior[0, 0] = 0.0  # no radial quaternion variance
    predictor = (
        cls(IDENTITY, rate, prior, psd)
        if propagation == "default"
        else cls(IDENTITY, rate, prior, psd, propagation=propagation)
    )
    result = simulate(
        Satellite(
            SatelliteGeometry(4.0, np.eye(3), []),
            ADCSSubsystem(sensors=[], estimator=predictor, N=16),
        ),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, rate), orbit()),
        CoupledSolver(CoupledRK4Propagator(dt=1 / 16), tf=1.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=16, estimated_covariance=True),
    )
    expected = _quarter_turn_noise(propagation == "default")
    if cls is AttitudeEKF:
        # Lift the rotation error to the quaternion at the exact endpoint
        # q = [1,0,0,-1]/sqrt(2) by differentiating Exp(error) times q.
        lift = np.zeros((7, 6))
        lift[:4, :3] = np.array(
            [[0, 0, 1], [1, -1, 0], [1, 1, 0], [0, 0, 1]]
        ) / np.sqrt(8)
        lift[4:, 3:] = np.eye(3)
        expected = lift @ expected @ lift.T
    recorded = np.asarray(result.satellites["sat_000"].fields["estimated_covariance"])[
        -1
    ]
    # Allow for RK4 error in the EKF endpoint and the small nonzero prior.
    np.testing.assert_allclose(
        recorded[: expected.size] / psd, expected.ravel(), atol=1e-7, rtol=0
    )
