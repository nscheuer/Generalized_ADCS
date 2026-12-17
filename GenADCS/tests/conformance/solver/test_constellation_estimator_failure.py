"""A constellation applies each spacecraft's own estimator failure policy."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate_constellation,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.OBC_subsystem import (
    EstimatorFailed,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)


def _member(policy: str, variance: float) -> tuple[Satellite, State]:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    rate = np.zeros(3)
    estimator = AttitudeMEKF(
        q, rate, np.diag([0.0] * 5 + [variance]), 0.0, propagation="constant_rate"
    )
    machine = StateMachine(
        initial="normal",
        modes=[Mode("normal"), Mode("fault")],
        transitions=[Transition("normal", "fault", EstimatorFailed())],
    )
    sat = Satellite(
        SatelliteGeometry(4.0, 0.1 * np.eye(3)),
        ADCSSubsystem(estimator=estimator),
        obc=OBCSubsystem(state_machine=machine, estimator_failure=policy),
    )
    state = State(
        AttitudeState(q, rate),
        OrbitalState.from_cartesian((0.0, 0.0, -7_000_000.0), (7500.0, 0.0, 0.0), 2_461_000.5),
    )
    return sat, state


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("first_policy,last_policy", [("zero", "raise"), ("raise", "zero")])
def test_estimator_failure_policy_is_per_member(
    backend: str, first_policy: str, last_policy: str
) -> None:
    # Only the first member overflows at tick 1 when dt² multiplies its rate variance.
    first, a = _member(first_policy, 1e306)
    last, b = _member(last_policy, 1e-6)

    def run():
        return simulate_constellation(
            [first, last],
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            [a, b],
            CoupledSolver(CoupledRK4Propagator(100.0), tf=200.0, progress=False),
            backend=backend,
            resultsformat=ResultsFormat(obc_mode=True, estimated_attitude=True),
        ).satellites

    with np.errstate(over="ignore", invalid="ignore"):
        if first_policy == "raise":
            with pytest.raises(ValueError, match=r"(?i)MEKF.*estimator failure.*tick 1"):
                run()
            return
        members = run()

    # The OBC observes the failure one tick after the estimate becomes invalid.
    failed, healthy = members["sat_000"], members["sat_001"]
    np.testing.assert_array_equal(failed.fields["obc_mode"][:, 0], [0, 0, 1])
    np.testing.assert_array_equal(healthy.fields["obc_mode"][:, 0], [0, 0, 0])
    assert np.isnan(failed.fields["estimated_attitude"][1:]).all()
    assert np.isfinite(healthy.fields["estimated_attitude"]).all()
