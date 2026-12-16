"""B-dot requires a pair of consecutive magnetometer readings."""

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.OBC_subsystem import (
    Mode,
    OBCSubsystem,
    StateMachine,
    Telecommand,
    Transition,
)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("legacy_order", [False, True])
def test_bdot_restarts_after_magnetometer_dropout(backend: str, legacy_order: bool) -> None:
    """No ADCS mode change, just an OBC mask that suppresses two readings."""
    dt, gain = 0.5, 1e4
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    machine = StateMachine(
        initial="start",
        modes=[
            Mode("start"),
            Mode("gap", bindings={"sensors": {"Magnetometer": False}}),
            Mode("resume", bindings={"sensors": {"Magnetometer": True}}),
        ],
        transitions=[
            Transition("start", "gap", Telecommand("OFF")),
            Transition("gap", "resume", Telecommand("ON")),
        ],
    )
    sensor = Magnetometer(np.zeros(3), identity, identity, 1.0, 1e-18 * np.eye(3), np.zeros(3))
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=0.1 * np.eye(3), panels=[]),
        adcs=ADCSSubsystem(
            sensors=[sensor],
            magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(v), 1.0) for v in np.eye(3)],
            controller=BDot(gain=gain),
        ),
        obc=OBCSubsystem(state_machine=machine, timeline=[(2 * dt, "OFF"), (4 * dt, "ON")]),
    )
    if legacy_order:
        obc = satellite.obc
        with pytest.warns(DeprecationWarning, match="obc="):
            satellite = Satellite(satellite.geometry, satellite.adcs, obc)
        assert satellite.obc is obc
    state = State(
        attitude=AttitudeState(orientation=identity, rates=(0.06, -0.05, 0.04)),
        orbit=OrbitalState.from_cartesian(
            position=(6_900_000.0, 0.0, 0.0),
            velocity=(0.0, 7_600.0, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    sat = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=6 * dt, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=1, commanded_magnetic_dipole=True, magnetometer_reading=True),
    ).satellites["sat_000"]
    b = np.asarray(sat.magnetometer_reading).reshape(7, 3)
    m = np.asarray(sat.commanded_magnetic_dipole).reshape(7, 3)
    assert np.all(np.isnan(b[2:4]))
    assert np.isfinite(b[[0, 1, 4, 5]]).all()
    expected = -gain * (b[[1, 5]] - b[[0, 4]]) / dt
    assert (np.linalg.norm(expected, axis=1) > 1e-4).all()
    assert np.max(np.abs(expected)) < 1.0
    np.testing.assert_allclose(m[[1, 5]], expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(m[[0, 2, 3, 4]], np.zeros((4, 3)))


def test_satellite_obc_and_spacecraft_state_machine_positional_order() -> None:
    from GenADCS.backends.python.hardware.state_machine import StateMachine as SpacecraftMachine

    geometry = SatelliteGeometry(mass=6.0, inertia=np.eye(3), panels=[])
    adcs = ADCSSubsystem()
    machine = SpacecraftMachine("science")
    obc = OBCSubsystem()
    current = Satellite(geometry, adcs, machine, obc)
    assert current.state_machine is machine and current.obc is obc
    with pytest.warns(DeprecationWarning, match="obc="):
        previous = Satellite(geometry, adcs, obc, machine)
    assert previous.state_machine is machine and previous.obc is obc
    with pytest.warns(DeprecationWarning, match="obc="):
        without_obc = Satellite(geometry, adcs, None, machine)
    assert without_obc.state_machine is machine and without_obc.obc is None
    with pytest.raises(TypeError, match="obc="):
        Satellite(geometry, adcs, obc, obc)
