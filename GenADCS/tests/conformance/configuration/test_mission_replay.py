"""Backend conversion must retain ordered switches and references to the rebuilt devices."""

from pathlib import Path

import numpy as np
import pytest

from GenADCS import AngularRateGoal, Gyroscope, OnboardInputs
from GenADCS.backends.shared.simulationresult import SimulationResult

from .conftest import IDENTITY, ZERO, assert_identical, load_backend

DT = 0.25
TORQUE = -2e-4
INITIAL_RATE = 0.003
INERTIA = 0.125
ROTOR = 0.001


def _mission(backend: str, owner: str, selector: str) -> SimulationResult:
    api = load_backend("python")
    hw = api.hardware
    gyro = Gyroscope(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-18, ZERO)
    wheel = hw.ReactionWheel(ZERO, np.eye(3)[0], ROTOR, -TORQUE, 0.01, name="W")
    masks: dict[str, object]
    if selector == "specific":
        masks = {
            "sensors": {"all": True, "Gyroscope": False},
            "actuators": {"all": True, "W": False},
        }
    elif selector == "wildcard":
        masks = {
            "sensors": {"Gyroscope": False, "all": True},
            "actuators": {"W": False, "all": True},
        }
    else:
        key: object = {"index": 0, "class": Gyroscope, "instance": gyro}[selector]
        masks = {"sensors": {key: False}, "actuators": {("reaction_wheel", 0): False}}

    def mode(name: str, **switches: object):
        return hw.ADCSMode(
            name,
            goal=AngularRateGoal([-0.1, 0, 0]),
            controller=hw.AttitudeController(feedback=hw.QuaternionPD(kp=0.001, kd=0.01)),
            **switches,
        )

    modes = [mode("drive")]
    bindings: dict[str, object] = masks if owner == "obc" else {}
    if owner == "adcs":
        modes.append(mode("second", **masks))
        bindings = {"adcs": "second"}
    adcs = hw.ADCSSubsystem(
        sensors=[gyro],
        reaction_wheels=[wheel],
        state_machine=hw.ADCSStateMachine("drive", modes),
    )
    command = hw.Telecommand("NEXT", **(masks if owner == "command" else {}))
    machine = hw.OBCStateMachine(
        "before",
        [hw.Mode("before"), hw.Mode("after", bindings=bindings)],
        [hw.Transition("before", "after", command)],
        timeline=[(2 * DT, "NEXT")],
    )
    obc = hw.OBCSubsystem(machine)
    satellite = hw.Satellite(hw.SatelliteGeometry(5.0, INERTIA * np.eye(3)), adcs, obc=obc)
    state = api.state.State(
        api.state.AttitudeState(IDENTITY, np.array([INITIAL_RATE, 0, 0])),
        api.state.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
        api.state.InternalState(wheel_momentum=np.zeros(1)),
    )
    result = api.simulate(
        satellite,
        api.env.Environment(),
        api.config.DynamicsConfig(forces=[], torques=[]),
        state,
        api.solver.CoupledSolver(
            api.propagation.CoupledRK4Propagator(DT), tf=4 * DT, progress=False
        ),
        backend=backend,
        # This rate controller has no estimator or wheel encoder. The gyro
        # is recorded to verify its switch independently of controller feedback.
        onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        resultsformat=api.ResultsFormat(
            N=1, gyroscope_reading=True, satellite_rate=True, reaction_wheel_torque=True
        ),
    )
    machine.timeline.clear()
    return result


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize("owner", ["adcs", "obc", "command"])
@pytest.mark.parametrize("selector", ["specific", "wildcard", "index", "class", "instance"])
def test_native_replay_keeps_switches(
    backend: str, owner: str, selector: str, tmp_path: Path
) -> None:
    original = _mission(backend, owner, selector)
    loaded = SimulationResult.load(original.save(tmp_path / "switches.h5"))
    # The wheel applies constant torque until the cutoff. Rates include only completed steps.
    step = np.arange(5)
    cutoff = 5 if selector == "wildcard" else 2
    expected_rate = INITIAL_RATE + TORQUE * DT * np.minimum(step, cutoff) / (INERTIA - ROTOR)
    for source in (original, loaded):
        replay = source.rerun(backend=backend)
        assert replay.backend == backend
        fields = replay.satellites["sat_000"].fields
        np.testing.assert_array_equal(
            np.isfinite(fields["gyroscope_reading"]).all(axis=1), step < cutoff
        )
        np.testing.assert_allclose(
            fields["reaction_wheel_torque"][:, 0],
            np.where(step < cutoff, TORQUE, 0),
            rtol=0,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            fields["satellite_rate"][:, 0], expected_rate, rtol=0, atol=1e-13
        )
        # The converted configuration must in turn be replayable.
        assert_identical(replay, replay.rerun())
