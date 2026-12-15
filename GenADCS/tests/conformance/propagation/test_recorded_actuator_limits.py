"""Electrical requests may exceed the actuator limits known to the plant."""

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.environment import IGRF14
from GenADCS.backends.shared.simulationresult.record import record_samples


def test_record_plant_limit_keeps_unclipped_commands():
    origin = (0.0, 0.0, 0.0)
    x = (1.0, 0.0, 0.0)
    y = (0.0, 1.0, 0.0)
    wheels = [
        ReactionWheel(origin, x, 1e-4, 1e-5, 0.5),
        ReactionWheel(origin, y, 1e-4, 2e-5, 0.5),
    ]
    mtqs = [Magnetorquer(origin, x, 0.005), Magnetorquer(origin, y, 0.02)]
    sat = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(reaction_wheels=wheels, magnetorquers=mtqs),
    )
    model = IGRF14()
    env = Environment(magnetic_field=model)
    fmt = ResultsFormat(
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        reaction_wheel_torque=True,
        magnetorquer_torque=True,
        total_torque=True,
    )
    epoch = 2461000.5
    state = np.zeros((1, 15))
    state[0, 0] = 1.0
    state[0, 7] = 7e6
    state[0, 11] = 7500.0
    logs = {
        "commanded_wheel_torque": np.array([[0.25, -1e-5]]),
        "commanded_magnetic_dipole": np.array([[-0.08, 0.01]]),
    }
    fields = (
        record_samples(
            np.array([0.0]),
            state,
            fmt,
            sat,
            env,
            DynamicsConfig(),
            epoch,
            "Python",
            logs,
        )
        .satellites["sat_000"]
        .fields
    )
    np.testing.assert_array_equal(fields["commanded_wheel_torque"][0], [0.25, -1e-5])
    np.testing.assert_array_equal(fields["commanded_magnetic_dipole"][0], [-0.08, 0.01])
    wheel = np.array([1e-5, -1e-5, 0.0])
    magnetic = np.cross(
        [-0.005, 0.01, 0.0], model.field_inertial_tesla(state[0, 7:10], epoch)
    )
    np.testing.assert_allclose(
        fields["reaction_wheel_torque"][0], wheel, atol=1e-18, rtol=0
    )
    np.testing.assert_allclose(
        fields["magnetorquer_torque"][0], magnetic, atol=1e-18, rtol=0
    )
    np.testing.assert_allclose(
        fields["total_torque"][0], wheel + magnetic, atol=1e-18, rtol=0
    )
