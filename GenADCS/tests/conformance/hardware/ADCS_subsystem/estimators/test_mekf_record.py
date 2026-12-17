"""MEKF constructor diagnostics and ResultsFormat select a union of fields."""

from types import ModuleType

import numpy as np
import pytest

import GenADCS as g

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
PRIOR = np.diag([0.1, 0.2, 0.3, 0.01, 0.02, 0.03])
PRIOR[0, 3] = PRIOR[3, 0] = 0.005


@pytest.mark.parametrize("source", ("constructor", "format", "neither"))
def test_mekf_record_selects_full_covariance(adcs_api: ModuleType, source: str) -> None:
    backend = {"python": "Python", "cpp": "C", "rust": "Rust"}[adcs_api.__name__.split(".")[2]]
    record = (
        ("estimated_covariance",) if source == "constructor" else ("estimated_rate_covariance",)
    )
    estimator = adcs_api.AttitudeMEKF(IDENTITY, np.zeros(3), PRIOR.copy(), 0.0, record=record)
    assert set(estimator.record) == set(record)
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.05 * np.eye(3), []),
        g.ADCSSubsystem(N=1, estimator=estimator),
    )
    state = g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5),
    )
    result = g.simulate(
        satellite,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=0.5, progress=False),
        backend=backend,
        resultsformat=g.ResultsFormat(
            N=1,
            estimated_covariance=source == "format",
            estimated_attitude_covariance=True,
        ),
    )
    fields = result.satellites["sat_000"].fields
    # No sensors. At t = 0 the complete estimate is the configured prior.
    assert fields["estimated_attitude_covariance"].shape == (2, 9)
    np.testing.assert_allclose(fields["estimated_attitude_covariance"][0], PRIOR[:3, :3].ravel())
    if source == "constructor":
        assert "estimated_rate_covariance" not in fields
    else:
        assert fields["estimated_rate_covariance"].shape == (2, 9)
        np.testing.assert_allclose(fields["estimated_rate_covariance"][0], PRIOR[3:, 3:].ravel())
    if source == "neither":
        assert "estimated_covariance" not in fields
    else:
        assert fields["estimated_covariance"].shape == (2, 36)
        np.testing.assert_allclose(fields["estimated_covariance"][0], PRIOR.ravel())


def test_mekf_record_set_and_invalid_field(adcs_api: ModuleType) -> None:
    estimator = adcs_api.AttitudeMEKF(
        IDENTITY, np.zeros(3), PRIOR, 0.0, record={"estimated_covariance"}
    )
    assert set(estimator.record) == {"estimated_covariance"}
    with pytest.raises(ValueError, match="diagnostic"):
        adcs_api.AttitudeMEKF(IDENTITY, np.zeros(3), PRIOR, 0.0, record=("estimated_inertia",))
