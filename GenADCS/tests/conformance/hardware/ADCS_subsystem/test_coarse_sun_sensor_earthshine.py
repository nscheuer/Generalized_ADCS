"""Coarse Sun sensor earthshine conformance in every backend.

Each backend is checked against the hand formula of GenADCS 0.2.2's point-Earth
model, k a (R/|r|)^2 max(r_hat . s_hat_earth, 0) max(n . nadir, 0), never
against another backend. In simulate() the expected clean reading is worked
with NumPy from the recorded satellite position and Sun vector (the Sun from
the Earth's centre is the satellite-to-Sun vector plus the position). The
truth attitude stays at identity, where body and inertial axes coincide in
either quaternion convention.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as PythonCoarseSunSensor,
)
from GenADCS.backends.shared.backend_names import BACKENDS

AU = 1.495978707e11  # IAU 2012 Resolution B2, metres
R_EARTH = 6378137.0  # WGS84
R_SAT = 6878137.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION = np.array([R_SAT, 0.0, 0.0])
NOON_SUN = AU * np.array([1.0, 0.0, 0.0]) - POSITION
NOON_EARTHSHINE = 0.5 * 0.3 * (R_EARTH / R_SAT) ** 2  # k a (R/r)^2, both cosines 1


def _css(adcs_api: Any, normal: Any, **kwargs: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.sensors").CoarseSunSensor(
        np.zeros(3),
        IDENTITY.copy(),
        IDENTITY.copy(),
        np.asarray(normal, dtype=float),
        0.5,
        10.0,
        1e-4,
        0.0,
        np.pi / 2.0,
        **kwargs,
    )


def test_object_reads_the_hand_value(adcs_api: Any) -> None:
    nadir = _css(adcs_api, (-1.0, 0.0, 0.0), albedo=0.3)
    assert nadir.albedo == 0.3 and nadir.earth_radius == R_EARTH
    for value in (
        nadir.noiseless_biasfree_measurement(NOON_SUN, IDENTITY, POSITION),
        nadir.noiseless_biased_measurement(NOON_SUN, IDENTITY, POSITION),
        nadir.earthshine_measurement(NOON_SUN, IDENTITY, POSITION),
    ):
        assert value == pytest.approx(NOON_EARTHSHINE, rel=1e-12)
    # Without a position the reading is the plain cosine law (Sun behind: 0).
    assert nadir.noiseless_biasfree_measurement(NOON_SUN, IDENTITY) == 0.0
    # Zenith-facing: direct Sun only; night side: no earthshine.
    zenith = _css(adcs_api, (1.0, 0.0, 0.0), albedo=0.3)
    assert zenith.noiseless_biasfree_measurement(
        NOON_SUN, IDENTITY, POSITION
    ) == pytest.approx(0.5, rel=1e-12)
    night = R_SAT * np.array([-0.1, np.sqrt(0.99), 0.0])
    facing_night = _css(adcs_api, -night / R_SAT, albedo=0.3)
    sun_at_night = AU * np.array([1.0, 0.0, 0.0]) - night
    assert facing_night.earthshine_measurement(sun_at_night, IDENTITY, night) == 0.0
    # 0.2.2's 45 deg case: both cosines are 1/sqrt(2).
    sun_45 = AU * np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0) - POSITION
    tilted = _css(adcs_api, (-1.0, 1.0, 0.0), albedo=0.3)
    assert tilted.earthshine_measurement(sun_45, IDENTITY, POSITION) == pytest.approx(
        NOON_EARTHSHINE / 2.0, rel=1e-12
    )


def test_object_jacobian_for_shaded_sun(adcs_api: Any) -> None:
    # The direct cosine is strictly negative, so only nadir (-x) contributes.
    # Its derivative for a small rotation about +z is n . (-y).
    normal = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    sensor = _css(adcs_api, normal, albedo=0.3)
    expected = np.array([0.0, 0.0, -NOON_EARTHSHINE / np.sqrt(2.0)])
    for jacobian, delta, scale in (
        (sensor.jacobian_relative_angle_vector, np.zeros(3), 1.0),
        (sensor.jacobian_relative_mrp, np.zeros(3), 4.0),
        (sensor.jacobian_relative_quaternion, IDENTITY, 2.0),
    ):
        np.testing.assert_array_equal(jacobian(NOON_SUN, IDENTITY, delta), np.zeros(3))
        row = jacobian(NOON_SUN, IDENTITY, delta, POSITION)
        np.testing.assert_allclose(row, scale * expected, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_earthshine_jacobian_uses_perturbed_attitude(adcs_api: Any, sign: float) -> None:
    # The +z turn brings nadir into view, the -z turn takes it out. Direct
    # sunlight stays in front and the total reading stays below saturation.
    angle = sign * 0.2
    c, s = np.cos(angle), np.sin(angle)
    normal = np.array([sign * 0.1, -np.sqrt(0.99), 0.0])
    sensor = _css(adcs_api, normal, albedo=0.3)
    sun = AU * np.array([0.5, -np.sqrt(0.75), 0.0]) - POSITION
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    # d(n . Rz(angle) v)/d(angle) = (Rz(angle) v x n)_z.
    expected = 0.5 * np.cross(rotation @ (sun / np.linalg.norm(sun)), normal)
    if sign > 0:
        # The geocentric Sun has elevation cosine 0.5.
        expected += 0.5 * NOON_EARTHSHINE * np.cross([-c, -s, 0.0], normal)
    # At noon the same turn swaps the visible source between Sun and nadir.
    noon = (
        NOON_EARTHSHINE * np.cross([-c, -s, 0.0], normal)
        if sign > 0
        else 0.5 * np.cross([c, s, 0.0], normal)
    )
    z = np.array([0.0, 0.0, 1.0])
    mrp = np.tan(angle / 4.0)
    q = np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])
    for jacobian, delta, scale in (
        (sensor.jacobian_relative_angle_vector, angle * z, 1.0),
        (sensor.jacobian_relative_mrp, mrp * z, 4.0 / (1.0 + mrp**2)),
        (sensor.jacobian_relative_quaternion, q, 2.0 / q[0]),
    ):
        row = jacobian(sun, IDENTITY, delta, POSITION)
        np.testing.assert_allclose(row, scale * expected, atol=1e-12, rtol=0.0)
        row = jacobian(NOON_SUN, IDENTITY, delta, POSITION)
        np.testing.assert_allclose(row, scale * noon, atol=1e-12, rtol=0.0)


def test_parameters_are_validated(adcs_api: Any) -> None:
    with pytest.raises(ValueError, match="albedo"):
        _css(adcs_api, (1.0, 0.0, 0.0), albedo=-0.1)
    with pytest.raises(ValueError, match="earth_radius"):
        _css(adcs_api, (1.0, 0.0, 0.0), earth_radius=0.0)
    sensor = _css(adcs_api, (1.0, 0.0, 0.0))
    assert sensor.albedo == 0.0 and sensor.earth_radius == R_EARTH
    sensor.albedo = 0.25
    sensor.earth_radius = 6.4e6
    assert sensor.albedo == 0.25 and sensor.earth_radius == 6.4e6
    with pytest.raises(ValueError, match="albedo"):
        sensor.albedo = np.nan
    assert sensor.albedo == 0.25
    with pytest.raises(ValueError, match="satellite-to-Sun"):
        sensor.earthshine_measurement(np.array([1.0, 0.0, 0.0]), IDENTITY, POSITION)


# simulate(): a sunlit orbit with the lit Earth below and six body faces.
JD = 2461000.5
# Approximate GCRF Sun direction at JD (DE421), used only to place the orbit.
SUN_DIRECTION_APPROX = np.array([-0.5215, -0.7829, -0.3394])
SUN_DIRECTION_APPROX /= np.linalg.norm(SUN_DIRECTION_APPROX)
_SIDE = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
_SIDE /= np.linalg.norm(_SIDE)
ORBIT_POSITION = R_SAT * (0.8 * SUN_DIRECTION_APPROX + 0.6 * _SIDE)
FACES = np.vstack((np.eye(3), -np.eye(3)))


def _simulate(backend: str, **kwargs: Any) -> Any:
    sensors = [
        PythonCoarseSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, face, 1.0, 1.5, 1e-6, 0.0, np.pi / 2.0,
            **kwargs,
        )
        for face in FACES
    ]
    env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / R_SAT))
    velocity = speed * np.cross(ORBIT_POSITION / R_SAT, _SIDE)
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(list(IDENTITY), [0.0, 0.0, 0.0]),
        GenADCS.OrbitalState.from_cartesian(list(ORBIT_POSITION), list(velocity), JD),
    )
    solver = GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(1.0), tf=3.0, progress=False)
    fmt = GenADCS.ResultsFormat(
        satellite_attitude=True,
        satellite_position=True,
        relative_sun_vector=True,
        eclipse_state=True,
        coarse_sun_sensor_clean=True,
        coarse_sun_sensor_reading=True,
    )
    result = GenADCS.simulate(
        sat,
        env,
        GenADCS.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=fmt,
        seed=5,
    )
    fields = result.satellites["sat_000"].fields
    return {name: np.asarray(fields[name], dtype=float) for name in fields}


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_adds_the_hand_earthshine(backend: str) -> None:
    on = _simulate(backend, albedo=0.3)
    assert np.all(on["eclipse_state"] > 0.0)
    np.testing.assert_allclose(
        on["satellite_attitude"],
        np.broadcast_to(IDENTITY, on["satellite_attitude"].shape),
        atol=1e-12,
    )
    sun = on["relative_sun_vector"]
    position = on["satellite_position"]
    sun_from_earth = sun + position
    radius = np.linalg.norm(position, axis=1, keepdims=True)
    r_hat = position / radius
    elevation = np.maximum(
        np.sum(r_hat * sun_from_earth, axis=1)
        / np.linalg.norm(sun_from_earth, axis=1),
        0.0,
    )
    assert np.all(elevation > 0.7)  # the Earth below is lit
    direct = np.maximum(
        (sun / np.linalg.norm(sun, axis=1, keepdims=True)) @ FACES.T, 0.0
    )
    shine = (
        0.3 * (R_EARTH / radius[:, 0]) ** 2 * elevation
    )[:, None] * np.maximum(-r_hat @ FACES.T, 0.0)
    expected = np.minimum(direct + shine, 1.5)
    assert np.max(shine) > 0.15  # a face sees a large earthshine
    np.testing.assert_allclose(on["coarse_sun_sensor_clean"], expected, atol=1e-9)
    # No new random draws: the noise is the same with and without earthshine.
    off = _simulate(backend)
    noise_on = on["coarse_sun_sensor_reading"] - on["coarse_sun_sensor_clean"]
    noise_off = off["coarse_sun_sensor_reading"] - off["coarse_sun_sensor_clean"]
    unclamped = (
        np.isfinite(noise_off)
        & (off["coarse_sun_sensor_clean"] > 0.01)
        & (on["coarse_sun_sensor_clean"] < 1.49)
    )
    assert np.count_nonzero(unclamped) >= 4
    np.testing.assert_allclose(noise_on[unclamped], noise_off[unclamped], atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_zero_albedo_is_bit_identical_to_the_default(backend: str) -> None:
    default = _simulate(backend)
    explicit = _simulate(backend, albedo=0.0)
    for name in ("coarse_sun_sensor_clean", "coarse_sun_sensor_reading"):
        np.testing.assert_array_equal(default[name], explicit[name])
