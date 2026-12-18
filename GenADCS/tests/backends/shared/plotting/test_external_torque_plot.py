"""The plotted truth must include every disturbance and exclude motor torque."""

from typing import Any

import numpy as np
import pytest
from matplotlib.figure import Figure

import GenADCS as g
from GenADCS.backends.python.dynamics import ConstantTorqueModel, StaticGravityGradientModel
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.shared.plotting import EstimatedExternalTorquePlot

Z = np.array([0.0, 0.0, 1.0])
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _run(wheel: bool, **options: Any) -> g.SimulationResult:
    geometry = g.SatelliteGeometry(5.0, 0.125 * np.eye(3), [])
    estimator = g.AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), 1e-4 * np.eye(9), 1e-8, estimate_external_torque=True, **options
    )
    adcs = g.ADCSSubsystem(estimator=estimator, N=1)
    if wheel:
        mode = ADCSMode(
            "spin",
            estimator=estimator,
            goal=g.AngularRateGoal(0.02 * Z),
            controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.001, kd=0.01)),
        )
        adcs = g.ADCSSubsystem(
            reaction_wheels=[g.ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 8e-6, 0.02)],
            state_machine=ADCSStateMachine(initial="spin", modes=[mode]),
            N=1,
        )
    return g.simulate(
        g.Satellite(geometry, adcs),
        g.Environment(),
        g.DynamicsConfig(
            forces=[], torques=[StaticGravityGradientModel(geometry), ConstantTorqueModel(3e-6 * Z)]
        ),
        g.State(
            g.AttitudeState(IDENTITY, np.zeros(3)),
            g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
            g.InternalState(wheel_momentum=np.zeros(int(wheel))),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=0.5, progress=False),
        backend="Python",
        onboard_inputs=g.OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
        resultsformat=g.ResultsFormat(
            estimated_external_torque=True,
            gravity_gradient_torque=True,
            disturbance_torque=True,
            environmental_torque=True,
            total_torque=True,
            AOCS_torque=True,
        ),
    )


def _lines(run: g.SimulationResult) -> dict[str, np.ndarray]:
    axes = Figure().subplots()
    plot: Any = EstimatedExternalTorquePlot()
    plot.draw(axes, [run], "single")
    assert axes.get_ylabel() == "Torque [N m]"
    return {str(line.get_label()): np.asarray(line.get_ydata()) for line in axes.lines}


@pytest.mark.parametrize("wheel", [False, True])
def test_partial_component_never_overrides_the_complete_sum(wheel: bool) -> None:
    run = _run(wheel)
    fields = run.satellites["sat_000"].fields
    disturbance = fields.pop("disturbance_torque")
    # Spherical inertia makes gravity-gradient torque zero. The wheel,
    # when present, contributes another 8 µN m in the same direction.
    np.testing.assert_allclose(fields["total_torque"][:, 2], 11e-6 if wheel else 3e-6)
    np.testing.assert_allclose(_lines(run)["tz (real)"], 3e-6)
    del fields["environmental_torque"]
    np.testing.assert_allclose(_lines(run)["tz (real)"], 3e-6)
    del fields["AOCS_torque"]
    if not wheel:
        np.testing.assert_allclose(_lines(run)["tz (real)"], 3e-6)
        del fields["total_torque"]
    with pytest.warns(UserWarning, match="environmental_torque=True"):
        assert "tz (real)" not in _lines(run)
    fields["disturbance_torque"] = disturbance
    np.testing.assert_allclose(_lines(run)["tz (real)"], 3e-6)


def test_filter_estimating_a_remainder_omits_the_full_sum() -> None:
    run = _run(False, disturbance_torques=("gravity_gradient",))
    with pytest.warns(UserWarning, match="residual"):
        assert "tz (real)" not in _lines(run)
