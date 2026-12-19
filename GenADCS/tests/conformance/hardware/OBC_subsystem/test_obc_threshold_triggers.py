"""Altitude, wheel saturation and ground station triggers on every backend.

Two modes switch on a trigger and on its negation, so the recorded mode should
equal the condition at every step. The expected condition is computed here from
the recorded states, not copied from another backend.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AltitudeAbove,
    AltitudeBelow,
    GroundStationElevationAbove,
    Mode,
    Not,
    OBCStateMachine,
    OBCSubsystem,
    Transition,
    Trigger,
    WheelSaturationAbove,
    WheelSaturationBelow,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.helpers.math.frames import ecef_to_gcrf_matrix

BACKENDS = ("Python", "C", "Rust")
EPOCH = 2_461_000.5
EARTH_RADIUS = 6_378_137.0
MAX_MOMENTUM = 0.01


def _run(
    backend: str,
    trigger: Trigger,
    dt: float,
    tf: float,
    *,
    radius: float = EARTH_RADIUS,
    position: np.ndarray | tuple[float, float, float] = (6_878_137.0, 0.0, 0.0),
) -> tuple[np.ndarray, ...]:
    """Return mode, position and wheel momentum during a slew on an eccentric orbit."""
    adcs = ADCSSubsystem(
        reaction_wheels=[
            ReactionWheel(np.zeros(3), axis, 1e-5, 0.002, MAX_MOMENTUM) for axis in np.eye(3)
        ],
        state_machine=ADCSStateMachine(
            initial="slew",
            modes=[
                ADCSMode(
                    "slew",
                    goal=QuaternionGoal(np.array([math.cos(0.6), 0.0, math.sin(0.6), 0.0])),
                    controller=AttitudeController(QuaternionPD(0.0006, 0.008)),
                )
            ],
        ),
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="off",
            modes=[Mode("off"), Mode("on")],
            transitions=[
                Transition("off", "on", trigger),
                Transition("on", "off", Not(trigger)),
            ],
        )
    )
    state = State(
        AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian(position, (0.0, 5500.0, 5500.0), EPOCH),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    body = Earth()
    body.reference_radius = radius
    result = simulate(
        Satellite(SatelliteGeometry(4.0, np.diag([0.03, 0.035, 0.02])), adcs=adcs, obc=obc),
        Environment(planetary_body=body),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            obc_mode=True, satellite_position=True, satellite_wheel_momenta=True
        ),
    )
    fields = result.satellites["sat_000"].fields
    return (
        fields["obc_mode"][:, 0],
        fields["satellite_position"],
        fields["satellite_wheel_momenta"],
    )


def _edges(values: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(values.astype(int)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("trigger_type", [AltitudeAbove, AltitudeBelow])
def test_altitude_trigger_and_its_negation(backend: str, trigger_type: type) -> None:
    mode, position, _ = _run(backend, trigger_type(600e3), 10.0, 6000.0)
    altitude = np.linalg.norm(position, axis=1) - EARTH_RADIUS
    expected = altitude > 600e3 if trigger_type is AltitudeAbove else altitude < 600e3
    assert len(_edges(expected)) == 2, "the orbit must cross the threshold up and down"
    np.testing.assert_array_equal(mode, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("trigger_type", [AltitudeAbove, AltitudeBelow])
def test_altitude_uses_body_radius(backend: str, trigger_type: type) -> None:
    # Same initial orbit, 500.5 km above default Earth and 499.5 km above the larger body.
    position = (EARTH_RADIUS + 500_500.0, 0.0, 0.0)
    for radius, above in [(EARTH_RADIUS, True), (EARTH_RADIUS + 1_000.0, False)]:
        mode, _, _ = _run(
            backend, trigger_type(500_000.0), 1.0, 2.0, position=position, radius=radius
        )
        expected = above if trigger_type is AltitudeAbove else not above
        np.testing.assert_array_equal(mode, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("trigger_type", [WheelSaturationAbove, WheelSaturationBelow])
def test_wheel_saturation_trigger_and_its_negation(backend: str, trigger_type: type) -> None:
    mode, _, momentum = _run(backend, trigger_type(0.05), 1.0, 300.0)
    fraction = np.abs(momentum).max(axis=1) / MAX_MOMENTUM
    expected = fraction > 0.05 if trigger_type is WheelSaturationAbove else fraction < 0.05
    assert len(_edges(expected)) == 2, "the slew must cross the threshold up and down"
    np.testing.assert_array_equal(mode, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("latitude", [-45.0, 45.0])
@pytest.mark.parametrize("elevation", [9.95, 10.05])
def test_ground_station_uses_geodetic_up(backend: str, latitude: float, elevation: float) -> None:
    # At ±45° the radius tilts about 0.19° toward the equator from the WGS84
    # normal. A northward sight line exposes opposite errors in the two hemispheres.
    longitude, height_km, threshold = -73.0, 3.0, 10.0
    lat, lon, el = map(math.radians, (latitude, longitude, elevation))
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    north = np.array(
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    )
    flattening = 1.0 / 298.257223563
    e2 = flattening * (2.0 - flattening)
    radius = EARTH_RADIUS / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    site = (radius + 1000.0 * height_km) * up
    site[2] -= radius * e2 * math.sin(lat)
    satellite = site + 1_800_000.0 * (math.cos(el) * north + math.sin(el) * up)
    position = ecef_to_gcrf_matrix(EPOCH, EPOCH) @ satellite
    trigger = GroundStationElevationAbove(
        latitude, longitude, alt_km=height_km, min_el_deg=threshold
    )
    mode, _, _ = _run(backend, trigger, dt=1.0, tf=0.0, position=position)
    assert mode[0] == (elevation >= threshold)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ground_station_trigger_covers_a_full_pass(backend: str) -> None:
    longitude, min_elevation, dt = 90.0, 5.0, 10.0
    mode, position, _ = _run(
        backend, GroundStationElevationAbove(0.0, longitude, min_el_deg=min_elevation), dt, 6000.0
    )
    # Rotate the station with the Earth rotation angle only. Precession and
    # nutation move it by less than 0.4 deg, which is under one step here.
    days = EPOCH - 2_451_545.0 + np.arange(len(mode)) * dt / 86_400.0
    angle = 2.0 * np.pi * (0.7790572732640 + 1.00273781191135448 * days)
    angle += math.radians(longitude)
    up = np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)])
    line = position - EARTH_RADIUS * up
    sine = np.sum(line * up, axis=1) / np.linalg.norm(line, axis=1)
    expected = sine >= math.sin(math.radians(min_elevation))

    assert mode[0] == 0 and mode[-1] == 0
    assert len(_edges(expected)) == 2, "the run must contain one complete pass"
    assert len(_edges(mode)) == 2
    np.testing.assert_allclose(_edges(mode), _edges(expected), atol=1)


@pytest.mark.parametrize(
    "trigger, dt, tf",
    [
        pytest.param(AltitudeAbove(600e3), 10.0, 6000.0, id="altitude_above"),
        pytest.param(AltitudeBelow(600e3), 10.0, 6000.0, id="altitude_below"),
        pytest.param(WheelSaturationAbove(0.05), 1.0, 300.0, id="saturation_above"),
        pytest.param(WheelSaturationBelow(0.05), 1.0, 300.0, id="saturation_below"),
        pytest.param(GroundStationElevationAbove(0.0, 90.0), 10.0, 6000.0, id="ground_station"),
    ],
)
def test_mode_changes_on_the_same_step(trigger: Trigger, dt: float, tf: float) -> None:
    reference = _run("Python", trigger, dt, tf)[0]
    for backend in ("C", "Rust"):
        np.testing.assert_array_equal(
            _run(backend, trigger, dt, tf)[0], reference, err_msg=f"{backend} differs"
        )
