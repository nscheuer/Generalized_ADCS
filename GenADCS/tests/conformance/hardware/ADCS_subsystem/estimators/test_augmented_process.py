"""Closed-form checks of augmented prediction through the public simulator."""

import numpy as np
import pytest

import GenADCS as g

from ._plain_propagation_scenarios import BACKENDS, IDENTITY, orbit

KINDS = ("AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF")
ZERO = np.zeros(3)
DT = 0.2


def _run(backend, estimator, *, rate=ZERO, bias=False, wheel=False, thrust=False):
    # A disabled gyro declares a bias state without applying a measurement.
    sensors = []
    if bias:
        gyro = g.Gyroscope(ZERO, IDENTITY, IDENTITY, 5.0, 1e-5 * np.eye(3), ZERO, estimate_bias=True)
        gyro.enabled = False
        sensors.append(gyro)
    wheel_args = {}
    if wheel:
        wheel_args["reaction_wheels"] = [g.ReactionWheel((0, 0, 0), (1, 0, 0), 0.01, 0.2, 1.0)]
    thrusters = (
        [
            g.Thruster(
                position=(0, 0.2, 0), orientation=(1, 0, 0), thrust=0.1, isp=220.0, enabled=True
            )
        ]
        if thrust
        else []
    )
    sat = g.Satellite(
        g.SatelliteGeometry(10.0, np.eye(3)),
        g.ADCSSubsystem(N=1, estimator=estimator, sensors=sensors, thrusters=thrusters, **wheel_args),
    )
    state = g.State(
        g.AttitudeState(IDENTITY, rate), orbit(),
        g.WheelMomentumState(wheel_momentum=[0.0]) if wheel else g.WheelMomentumState(),
    )
    return g.simulate(
        sat, g.Environment(), g.DynamicsConfig(forces=[], torques=[]), state,
        g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=DT, progress=False),
        onboard_inputs=g.OnboardInputs(wheel_momentum="ideal" if wheel else None),
        backend=backend, resultsformat=g.ResultsFormat(
            estimated_rate=True, estimated_attitude=True, estimated_covariance=True,
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_bias_only_respects_filter_inertia_and_propagation(backend, kind):
    # Axisymmetric J = diag(a,a,c) gives wx + i wy = wx0 exp(i (c-a) wz t/a).
    # The actual plant is spherical so the truth rate stays constant.
    rate = np.array([0.05, 0.0, 0.1])
    kwargs = dict(inertia=np.diag([0.1, 0.1, 0.15]))
    args = IDENTITY, rate, 1e-12 * np.eye(9), 0.0
    cls = getattr(g, kind)
    dyn = _run(backend, cls(*args, **kwargs), rate=rate, bias=True)
    frozen = _run(backend, cls(*args, propagation="constant_rate", **kwargs), rate=rate, bias=True)
    angle = 0.5 * rate[2] * DT
    expected = [rate[0] * np.cos(angle), rate[0] * np.sin(angle), rate[2]]
    np.testing.assert_allclose(dyn.satellite_rate[1], rate, atol=1e-14, rtol=0)
    np.testing.assert_allclose(frozen.estimated_rate[1], rate, atol=1e-13, rtol=0)
    np.testing.assert_allclose(dyn.estimated_rate[1], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_bias_only_adds_held_command_noise_once(backend, kind):
    # The wheel axis has effective bus inertia 0.11 - 0.01 = 0.10 kg m².
    # A scalar command error u held for dt gives dw=u*dt/J_bus and
    # dtheta=-u*dt²/(2 J_bus). Subtract a noiseless run to isolate Q.
    def covariance(sigma):
        estimator = getattr(g, kind)(
            IDENTITY, ZERO, 1e-12 * np.eye(9), 0.0,
            inertia=0.11 * np.eye(3), control_noise=np.array([sigma]),
        )
        member = _run(backend, estimator, bias=True, wheel=True)
        return member.estimated_covariance[1].reshape(9, 9)

    sigma = 1e-3
    perturbation = np.zeros(9)
    perturbation[[0, 3]] = sigma / 0.1 * np.array([-0.5 * DT**2, DT])
    np.testing.assert_allclose(
        covariance(sigma) - covariance(0.0), np.outer(perturbation, perturbation),
        atol=1e-16, rtol=1e-9,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", KINDS)
def test_unknown_torque_sums_with_selected_disturbances(backend, kind):
    # Measured change is driven by +0.005 N m estimated external torque
    # and a -0.02 N m known thruster torque. Estimated inertia overrides
    # both the satellite's unit inertia and the specified fixed inertia.
    estimator = getattr(g, kind)(
        IDENTITY, ZERO, 1e-14 * np.eye(15), 0.0,
        inertia=0.7 * np.eye(3), estimate_inertia=True, initial_inertia=0.5 * np.eye(3),
        estimate_external_torque=True, initial_external_torque=np.array([0., 0., 0.005]),
        disturbance_torques=("thruster",),
    )
    member = _run(backend, estimator, thrust=True)
    expected = DT * (0.005 - 0.02) / 0.5
    np.testing.assert_allclose(member.estimated_rate[1], [0., 0., expected], atol=1e-11, rtol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_augmented_options_survive_estimate_handoff(adcs_api, kind):
    cls = getattr(adcs_api, kind)
    args = IDENTITY, ZERO, np.eye(6), 0.0
    estimator = cls(
        *args, inertia=2 * np.eye(3), disturbance_torques=("gravity_gradient",),
        control_noise=np.array([0.001]),
    )
    copy, _ = estimator.import_estimate(estimator.export_estimate())
    assert copy.propagation == "dynamics"
    assert tuple(copy.disturbance_torques) == ("gravity_gradient",)
    np.testing.assert_array_equal(copy.inertia, 2 * np.eye(3))
    np.testing.assert_array_equal(copy.control_noise, [0.001])
    with pytest.raises(ValueError, match="dynamics"):
        cls(IDENTITY, ZERO, np.eye(9), 0.0, propagation="constant_rate", estimate_external_torque=True)


def test_estimate_inertia_wheel_command_vs_observed_impulse():  # pyright: ignore[reportUnknownParameterType]
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_process import (
        propagate_point,  # pyright: ignore[reportUnknownVariableType]
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model import (
        ENVIRONMENT_SIZE,
        process_model,  # pyright: ignore[reportUnknownVariableType]
    )

    state = np.array([0.05, 0.06, 0.07, 0.0, 0.0, 0.0])
    meta = np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    env = np.full(ENVIRONMENT_SIZE, np.nan)
    env[14:17] = 0.0
    expected = 0.001 / (0.05 - 0.003)

    # Raw motor command (+0.001 N m) with non-zero rotor inertia (0.003 kg m^2).
    model_raw = process_model(  # pyright: ignore[reportUnknownVariableType]
        1,
        0,
        np.eye(3),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([0.003]),
        np.zeros((0, 3)),
        np.zeros(1),
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        np.zeros(0),
        np.zeros(0),
        np.zeros((0, 3)),
        np.zeros(3),
        3.986004415e14,
    )
    inputs_raw = (np.array([0.001]), np.array([0.0]), env, env)
    _, w_raw = propagate_point(IDENTITY, ZERO, state, meta, model_raw, inputs_raw, 1.0)  # pyright: ignore[reportUnknownVariableType]
    np.testing.assert_allclose(w_raw, [expected, 0.0, 0.0], atol=1e-13, rtol=0)  # pyright: ignore[reportUnknownArgumentType]

    # Observed impulse (+0.001 * 50/47 N m) with zeroed rotor inertia.
    model_imp = process_model(  # pyright: ignore[reportUnknownVariableType]
        1,
        0,
        np.eye(3),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([0.0]),
        np.zeros((0, 3)),
        np.zeros(1),
        np.zeros((0, 3)),
        np.zeros((0, 3)),
        np.zeros(0),
        np.zeros(0),
        np.zeros((0, 3)),
        np.zeros(3),
        3.986004415e14,
    )
    inputs_imp = (np.array([0.001 * 50.0 / 47.0]), np.array([0.0]), env, env)
    _, w_imp = propagate_point(IDENTITY, ZERO, state, meta, model_imp, inputs_imp, 1.0)  # pyright: ignore[reportUnknownVariableType]
    np.testing.assert_allclose(w_imp, [expected, 0.0, 0.0], atol=1e-13, rtol=0)  # pyright: ignore[reportUnknownArgumentType]
