"""Actuator snapshots and their angular response for every source and backend."""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
)
from GenADCS.backends.shared.actuator_records import (
    Thruster,
    Torquer,
    Wheel,
    lower_actuator,
    prepare_actuators,
)

O = (0.0, 0.0, 0.0)
X = (1.0, 0.0, 0.0)
Y = (0.0, 1.0, 0.0)
Z = (0.0, 0.0, 1.0)


def _devices(api: ModuleType) -> ADCSSubsystem:
    return ADCSSubsystem(
        reaction_wheels=[api.ReactionWheel(O, (0.0, 0.0, 2.0), 0.125, 0.1, 0.5)],
        magnetorquers=[api.Magnetorquer(O, (0.0, 3.0, 4.0), 0.04)],
        thrusters=[
            api.Thruster(
                X, X, 0.2, 100.0, misalignment=(0.0, 0.0, np.pi / 2), bias=0.05, enabled=True
            ),
            api.Thruster(X, Y, 0.2, 100.0, bias=-0.5, enabled=True),
            api.Thruster(X, Z, 0.2, 100.0, enabled=False),
        ],
    )


def _simulation(adcs: ADCSSubsystem, backend: str) -> Any:
    geometry = SatelliteGeometry(4.0, np.eye(3), center_of_mass=(0.5, 0.0, 0.0))
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
        WheelMomentumState(wheel_momentum=[0.0]),
    )
    api = import_module(f"GenADCS.backends.{backend}.simulate")
    return api.simulate(
        Satellite(geometry, adcs=adcs),
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(0.1), tf=1.0, progress=False),
        resultsformat=ResultsFormat(N=1, satellite_rate=True, satellite_wheel_momenta=True),
    ).satellites["sat_000"]


def test_actuator_records_and_buffers(adcs_api: ModuleType) -> None:
    adcs = _devices(adcs_api)
    (wheel,) = adcs.reaction_wheels
    (torquer,) = adcs.magnetorquers
    assert lower_actuator(wheel, Wheel, 0) == ((0.0, 0.0, 2.0), 0.125, 0.1, 0.5, O, 0.0, 0.0)
    assert lower_actuator(torquer, Torquer, 0) == ((0.0, 3.0, 4.0), 0.04)
    assert lower_actuator(adcs.thrusters[0], Thruster, 0) == (
        X,
        (0.0, 0.0, np.pi / 2),
        X,
        0.2,
        0.05,
        True,
    )

    inertia = np.eye(3)
    center = np.array([0.5, 0.0, 0.0])
    plant = prepare_actuators(adcs, inertia, center, is_model=False)
    np.testing.assert_array_equal(plant.wheel_axes, [Z])
    np.testing.assert_array_equal(plant.wheel_max_torque, [0.1])
    np.testing.assert_array_equal(plant.inverse_bus_inertia, np.diag([1.0, 1.0, 8.0 / 7.0]))
    np.testing.assert_array_equal(plant.mtq_axes, [[0.0, 0.6, 0.8]])
    np.testing.assert_allclose(plant.thruster_axes, [Y, Y, Z], atol=1e-15)
    np.testing.assert_array_equal(plant.thruster_arms, [[0.5, 0.0, 0.0]] * 3)
    np.testing.assert_array_equal(plant.thruster_enabled, [True, True, False])
    np.testing.assert_array_equal(plant.thruster_thrust, [0.25, 0.0, 0.2])
    assert all(array.flags.c_contiguous for array in plant)
    model = prepare_actuators(adcs, inertia, center, is_model=True)
    plant.wheel_commands[0] = 0.01
    plant.dipole_commands[0] = 0.02
    plant.thruster_enabled[0] = False
    assert model.wheel_commands[0] == model.dipole_commands[0] == 0.0
    assert model.thruster_enabled[0]
    np.testing.assert_array_equal(inertia, np.eye(3))


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_angular_response_to_a_tilted_thruster(adcs_api: ModuleType, backend: str) -> None:
    # The first thruster applies 0.25 N along +y at x=0.5 m from the COM.
    # The second clips at zero, the third is disabled. With a free rotor
    # on +z the bus has Izz = 1 - 1/8. After one second w_z = (1/8)/(7/8).
    run = _simulation(_devices(adcs_api), backend)
    np.testing.assert_allclose(run.satellite_rate[-1], [0.0, 0.0, 1.0 / 7.0], rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(run.satellite_wheel_momenta[-1], [-1.0 / 56.0], rtol=0.0, atol=1e-13)


def test_empty_actuator_lists_have_consistent_shapes() -> None:
    arrays = prepare_actuators(ADCSSubsystem(), np.eye(3), np.zeros(3), is_model=False)
    for field in (arrays.wheel_axes, arrays.mtq_axes, arrays.thruster_axes, arrays.thruster_arms):
        assert field.shape == (0, 3)
        assert field.dtype == np.float64
    assert arrays.thruster_enabled.shape == (0,)
    assert arrays.thruster_enabled.dtype == np.bool_


def test_snapshot_does_not_alias_orientation() -> None:
    axis: Any = np.array(Z)
    wheel = ReactionWheel(O, Z, 0.125, 0.1, 0.5)
    wheel.orientation = axis
    record = lower_actuator(wheel, Wheel, 0)
    axis[:] = X
    assert record.orientation == Z


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("name", ("ReactionWheel", "CustomWheel"))
def test_actuator_subclass_is_rejected(backend: str, name: str) -> None:
    subclass = type(name, (ReactionWheel,), {})
    wheel = subclass(O, Z, 0.125, 0.1, 0.5)
    with pytest.raises(
        NotImplementedError, match=rf"ReactionWheel\[0\].*{name}.*built-in ReactionWheel"
    ):
        _simulation(ADCSSubsystem(reaction_wheels=[wheel]), backend)


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_missing_field_does_not_get_a_default(backend: str) -> None:
    wheel = ReactionWheel(O, Z, 0.125, 0.1, 0.5)
    delattr(wheel, "max_torque")
    with pytest.raises(ValueError, match=r"ReactionWheel\[0\].*max_torque"):
        _simulation(ADCSSubsystem(reaction_wheels=[wheel]), backend)
