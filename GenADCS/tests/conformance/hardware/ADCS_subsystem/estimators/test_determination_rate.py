"""Determination methods can supply body rate before the first navigation fix."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    AngularRateMonitor,
    Mode,
    OBCSubsystem,
    StateMachine,
)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("estimator", [g.AttitudeQUEST, g.AttitudeTRIAD, g.AttitudeREQUEST])
@pytest.mark.parametrize("delayed_fix", [False, True])
@pytest.mark.parametrize("clip_last", [False, True])
def test_gyro_without_earth_reference(
    backend: str,
    estimator: type[g.AttitudeQUEST | g.AttitudeTRIAD | g.AttitudeREQUEST],
    delayed_fix: bool,
    clip_last: bool,
) -> None:
    zero = np.zeros(3)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # The last gyro is mounted a half-turn about Z and calibrated onboard.
    bias = np.array([0.003, -0.004, 0.002])
    limit = 0.015 if clip_last else 1.0
    gyros = [
        g.Gyroscope(zero, identity, identity, 1.0, 1e-6 * np.eye(3), zero),
        g.Gyroscope(zero, np.array([0.0, 0.0, 0.0, 1.0]), identity, limit, 1e-12 * np.eye(3), bias),
    ]
    earth = g.FineEarthSensor(zero, identity, identity, 1e-8 * np.eye(2), np.zeros(2), np.ones(2))
    controller = g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.01))
    modes = [
        ADCSMode(
            name,
            controller=controller,
            goal=g.AngularRateGoal(zero),
            sensors={"GNSS": not enabled} if delayed_fix else {"Gyroscope": enabled},
        )
        for name, enabled in (("track", True), ("mute", False))
    ]
    receiver = [g.GNSS(1e-8 * np.eye(6), np.zeros(6))] if delayed_fix else []
    adcs = g.ADCSSubsystem(
        N=1,
        sensors=[*gyros, earth, *receiver],
        orbit_estimator=g.OrbitGNSS() if delayed_fix else None,
        estimator=estimator(),
        reaction_wheels=[g.ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.001, 0.01, 0.1)],
        state_machine=ADCSStateMachine("track", modes, timeline=[(0.5, "mute")]),
    )
    obc = OBCSubsystem(
        state_machine=StateMachine("watch", [Mode("watch"), Mode("safe")]),
        fdir=FDIR([AngularRateMonitor(0.01)], safe_mode="safe"),
    )
    sat = g.Satellite(g.SatelliteGeometry(5.0, 0.1 * np.eye(3)), adcs, obc=obc)
    result = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        g.State(
            g.AttitudeState(identity, np.array([0.02, 0.0, 0.0])),
            g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
            g.WheelMomentumState(wheel_momentum=np.zeros(1)),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=1.0, progress=False),
        backend=backend,
        seed=30,
        onboard_inputs=g.OnboardInputs(
            on_missing="raise" if delayed_fix else "inhibit", wheel_momentum="ideal"
        ),
        model_satellite=sat,
        resultsformat=g.ResultsFormat(
            N=1,
            obc_mode=True,
            gyroscope_reading=True,
            estimated_position=delayed_fix,
            estimated_rate=True,
            estimated_attitude=True,
            commanded_wheel_torque=True,
        ),
    )
    fields = result.satellites["sat_000"].fields
    if clip_last:
        assert fields["gyroscope_reading"][0, 3] == -limit
        rate = fields["gyroscope_reading"][0, :3]
    else:
        rate = (fields["gyroscope_reading"][0, 3:] - bias) * [-1, -1, 1]
    np.testing.assert_allclose(fields["estimated_rate"][0], rate, atol=1e-14, rtol=0)
    assert np.isnan(fields["estimated_attitude"][0]).all()
    # The controller sees the gyro immediately and the OBC one tick later.
    np.testing.assert_array_equal(fields["obc_mode"][:2, 0], [0, 1])
    assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(-0.01 * rate[0], abs=1e-14)
    if delayed_fix:
        assert np.isnan(fields["estimated_position"][0]).all()
        assert np.isfinite(fields["estimated_position"][1:]).all()
        return
    assert np.isnan(fields["estimated_attitude"][1:]).all()
    # Once disabled, the previous reading must not keep driving the wheel.
    assert np.isnan(fields["estimated_rate"][1:]).all()
    assert not np.any(fields["commanded_wheel_torque"][1:])
