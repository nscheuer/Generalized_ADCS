"""``prepare_model`` builds the controller and estimator view of a model satellite."""

import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
    DynamicsConfig,
    Environment,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem, Magnetorquer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.propagation._control_loop import prepare_model
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    prepare_runtime,
)
from GenADCS.backends.python.dynamics import StaticGravityGradientModel


def _satellite(inertia: np.ndarray, axis: tuple[float, float, float], mis: np.ndarray) -> Satellite:
    zero = np.zeros(3)
    return Satellite(
        SatelliteGeometry(4.0, inertia),
        adcs=ADCSSubsystem(
            reaction_wheels=[ReactionWheel(zero, axis, 2e-5, 5e-3, 5e-2)],
            magnetorquers=[Magnetorquer(zero, (0.0, 0.0, 1.0), 0.2)],
            sensors=[
                Magnetometer(zero, np.array([1.0, 0.0, 0.0, 0.0]), mis, 1e-3, np.eye(3) * 1e-16, zero)
            ],
        ),
    )


def test_no_model_returns_the_truth_objects() -> None:
    truth = _satellite(np.diag([0.03, 0.04, 0.05]), (0.0, 0.0, 1.0), np.array([1.0, 0.0, 0.0, 0.0]))
    env = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    runtime = prepare_runtime(truth, env, DynamicsConfig(forces=[], torques=[]))
    config = prepare_sensors(truth.adcs.sensors, env)
    for model in (None, truth):
        model_runtime, model_config = prepare_model(truth, model, runtime, config, env)
        assert model_runtime is runtime and model_config is config


def test_model_hardware_with_shared_commands_and_flags() -> None:
    """Hardware fields come from the model; buffers the plant reads stay shared."""
    inertia = np.diag([0.03, 0.04, 0.05])
    truth = _satellite(inertia, (0.0, 0.0, 1.0), np.array([1.0, 0.0, 0.0, 0.0]))
    half = np.radians(1.0) / 2.0
    mis = np.array([np.cos(half), np.sin(half), 0.0, 0.0])
    model = _satellite(1.1 * inertia, (0.0, 0.6, 0.8), mis)
    env = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    # A gravity-gradient model is checked against the truth inertia only.
    dynamics = DynamicsConfig(forces=[], torques=[StaticGravityGradientModel(truth.geometry)])
    runtime = prepare_runtime(truth, env, dynamics)
    config = prepare_sensors(truth.adcs.sensors, env)
    model_runtime, model_config = prepare_model(truth, model, runtime, config, env)

    np.testing.assert_array_equal(model_runtime.inertia, 1.1 * inertia)
    np.testing.assert_allclose(model_runtime.inverse_inertia @ (1.1 * inertia), np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(model_runtime.wheel_axes, [[0.0, 0.6, 0.8]])
    # J_bus = J - I_w a a^T with the model's axis.
    bus = 1.1 * inertia - 2e-5 * np.outer([0.0, 0.6, 0.8], [0.0, 0.6, 0.8])
    np.testing.assert_allclose(model_runtime.inverse_bus_inertia @ bus, np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(model_config[2][0], mis)
    np.testing.assert_array_equal(config[2][0], [1.0, 0.0, 0.0, 0.0])
    # The plant applies the commands the controller writes and the hardware
    # masks switch a device in both views.
    assert model_runtime.wheel_commands is runtime.wheel_commands
    assert model_runtime.dipole_commands is runtime.dipole_commands
    assert model_runtime.thruster_enabled is runtime.thruster_enabled
    assert model_config[8] is config[8]
    # The environment is the truth's.
    assert model_runtime.magnetic_g is runtime.magnetic_g
    assert model_runtime.gravity_gradient and model_runtime.mu == runtime.mu


def test_each_estimator_table_row_holds_its_own_model() -> None:
    """Hardware is shared unless overridden. Saturation settings belong to the filter.

    The subsystem estimator has no model and a mode estimator has one with a
    1 degree magnetometer misalignment, a tilted wheel and a 10 % larger
    inertia. Both rows share the truth enable flags.
    """
    from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.saturation import (
        CENSORED,
        DISCARD,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
        ADCSMode,
        ADCSStateMachine,
    )
    from GenADCS.backends.python.propagation._control_loop import prepare_control_loop
    from GenADCS.backends.shared.validation import resolve_estimator_models

    def mekf(policy: str = "discard") -> AttitudeMEKF:
        return AttitudeMEKF(
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            1e-2 * np.eye(6),
            1e-8,
            saturation_policy=policy,
        )

    inertia = np.diag([0.03, 0.04, 0.05])
    unit = np.array([1.0, 0.0, 0.0, 0.0])
    truth = _satellite(inertia, (0.0, 0.0, 1.0), unit)
    subsystem, mode_estimator = mekf(), mekf("censored")
    truth.adcs.estimator = subsystem
    truth.adcs.state_machine = ADCSStateMachine(
        initial="a", modes=[ADCSMode(name="a"), ADCSMode(name="b", estimator=mode_estimator)]
    )
    half = np.radians(1.0) / 2.0
    mis = np.array([np.cos(half), np.sin(half), 0.0, 0.0])
    model = _satellite(1.1 * inertia, (0.0, 0.6, 0.8), mis)
    env = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    runtime = prepare_runtime(truth, env, DynamicsConfig(forces=[], torques=[]))
    config = prepare_sensors(truth.adcs.sensors, env)
    entries = resolve_estimator_models(truth, None, [(mode_estimator, model)])
    assert [m for _, m in entries] == [None, model]

    original_scalars = config.scalars.copy()
    prepared = prepare_control_loop(
        truth, runtime, np.array([5e-3]), inertia, config, env, None, entries
    )
    est_rt, est_table = prepared[10], prepared[12]
    assert est_table.model_satellites == [None, None, model]
    # The physical sensor table must not acquire either filter's settings.
    assert est_rt.sensor_models[0] is config
    np.testing.assert_array_equal(config.scalars, original_scalars)
    inherited = est_rt.sensor_models[1]
    override = est_rt.sensor_models[2]
    assert isinstance(inherited, type(config)) and isinstance(override, type(config))
    for field in config._fields:
        if field != "scalars":
            assert getattr(inherited, field) is getattr(config, field)
    np.testing.assert_array_equal(inherited.scalars[:, 0], original_scalars[:, 0])
    np.testing.assert_array_equal(inherited.scalars[0, 1:3], [DISCARD, 1.0])
    np.testing.assert_array_equal(override.scalars[0, 1:3], [CENSORED, 1.0])
    np.testing.assert_array_equal(est_rt.wheel_axes[1], [[0.0, 0.0, 1.0]])
    # Row 2 holds its own model, with the truth enable flags.
    np.testing.assert_array_equal(est_rt.sensor_models[2][2][0], mis)
    assert est_rt.sensor_models[2][8] is config[8]
    np.testing.assert_array_equal(est_rt.wheel_axes[2], [[0.0, 0.6, 0.8]])
    # Process models: entry 1 is the inertia, entry 3 the wheel axes.
    np.testing.assert_array_equal(est_rt.models[1][1], inertia)
    np.testing.assert_array_equal(est_rt.models[2][1], 1.1 * inertia)
    np.testing.assert_array_equal(est_rt.models[2][3], [[0.0, 0.6, 0.8]])
