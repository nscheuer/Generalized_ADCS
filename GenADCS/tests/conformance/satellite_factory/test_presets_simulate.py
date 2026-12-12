"""Every satellite preset simulates on every backend.

Each preset runs 20 coupled RK4 steps of 0.1 s with its own gravity-gradient,
drag and SRP torques under IGRF14, DE421 and NRLMSISE-00, in sunlight. Checks
use independent invariants rather than another backend: a mounting rotation
keeps vector length, so each clean magnetometer reading has the norm of the
IGRF field and each clean gyroscope reading the norm of the body rate; a
clean Sun-sensor pair reads ``k a . s`` and a clean photodiode ``k max(n . s,
0)`` from the recorded Sun vector and the truth attitude; a clean star tracker
reports the mounting rotation composed with the truth attitude.
"""

from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS import satellite_factory
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    CoarseSunSensorPair,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.shared.backend_names import BACKENDS

PRESETS = (
    "create_beavercube1_cubesat",
    "create_beavercube2_cubesat",
    "create_3_3_beavercube2_cubesat",
    "create_brite_austria",
    "create_estcube1_cubesat",
    "create_lightsail2",
    "create_moveii_cubesat",
    "create_rax1_cubesat",
    "create_rax2_cubesat",
)
JD = 2461000.5
# Approximate GCRF Sun direction at JD, used only to put the orbit in sunlight.
SUN_DIRECTION = np.array([-0.5215, -0.7829, -0.3394]) / np.linalg.norm([-0.5215, -0.7829, -0.3394])
RADIUS = 6_878_137.0
ATTITUDE = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])
# Presets with a star tracker (BRITE-Austria, boresight body +Z) start here
# instead: the boresight is then about 122 deg from nadir and 58 deg from the
# Sun, clear of the Earth's disc (68 deg at this radius) and of the Sun cone.
# ATTITUDE would put the boresight 50 deg from nadir, inside the Earth's disc.
TRACKER_ATTITUDE = np.array([0.1, 0.9, 0.2, -0.3]) / np.linalg.norm([0.1, 0.9, 0.2, -0.3])
RATE = np.array([0.01, -0.02, 0.015])
FORMAT = GenADCS.ResultsFormat(
    satellite_attitude=True,
    satellite_rate=True,
    satellite_wheel_momenta=True,
    relative_sun_vector=True,
    magnetic_field=True,
    eclipse_state=True,
    gravity_gradient_torque=True,
    aerodynamic_torque=True,
    solar_radiation_torque=True,
    magnetic_torque=True,
    magnetometer_clean=True,
    magnetometer_reading=True,
    gyroscope_clean=True,
    gyroscope_reading=True,
    coarse_sun_sensor_clean=True,
    coarse_sun_sensor_reading=True,
    coarse_sun_sensor_pair_clean=True,
    coarse_sun_sensor_pair_reading=True,
    autonomous_star_tracker_clean=True,
    autonomous_star_tracker_reading=True,
)


def run_preset(name: str, backend: str) -> tuple[Any, dict[str, np.ndarray]]:
    preset = getattr(satellite_factory, name)(rng=3) if name not in (
        "create_brite_austria", "create_lightsail2", "create_moveii_cubesat"
    ) else getattr(satellite_factory, name)()
    env = GenADCS.Environment(
        planetary_body=GenADCS.Earth(),
        ephemeris=GenADCS.DE421(),
        magnetic_field=GenADCS.IGRF14(),
        atmosphere=GenADCS.NRLMSISE00(),
    )
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    velocity = np.cross(SUN_DIRECTION, [0.0, 0.0, 1.0])
    velocity *= speed / np.linalg.norm(velocity)
    wheels = len(preset.satellite.adcs.reaction_wheels)
    internal = (
        GenADCS.InternalState(wheel_momentum=np.zeros(wheels)) if wheels else GenADCS.InternalState()
    )
    has_tracker = any(type(s) is AutonomousStarTracker for s in preset.satellite.adcs.sensors)
    attitude = TRACKER_ATTITUDE if has_tracker else ATTITUDE
    state = GenADCS.State(
        GenADCS.AttitudeState(list(attitude), list(RATE)),
        GenADCS.OrbitalState.from_cartesian(list(RADIUS * SUN_DIRECTION), list(velocity), JD),
        internal=internal,
    )
    solver = GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(0.1), tf=2.0, progress=False)
    result = GenADCS.simulate(
        preset.satellite, env, preset.dynamics(), state, solver,
        backend=backend, resultsformat=FORMAT, seed=5,
    )
    fields = {k: np.asarray(v, dtype=float) for k, v in result.satellites["sat_000"].fields.items()}
    return preset, fields


def _count(preset: Any, kind: type) -> int:
    return sum(type(s) is kind for s in preset.satellite.adcs.sensors)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", PRESETS)
def test_preset_simulates_with_consistent_readings(name: str, backend: str) -> None:
    preset, fields = run_preset(name, backend)
    rows = fields["satellite_attitude"].shape[0]
    assert rows == 21
    assert np.all(fields["eclipse_state"] > 0.0)
    for key in ("satellite_attitude", "satellite_rate", "gravity_gradient_torque",
                "aerodynamic_torque", "solar_radiation_torque", "magnetic_field"):
        assert np.all(np.isfinite(fields[key])), key
    # Drag and SRP push each lit face along its normal and along the flow or
    # Sun line. For a box centred on its centre of mass the lever arms are
    # parallel to the normals and sum, weighted by the projected areas, to a
    # vector along the flow or Sun line, so both torques vanish. LightSail 2's
    # centre of mass sits 0.137 m off the sail plane, so its torques do not.
    drag = np.linalg.norm(fields["aerodynamic_torque"], axis=1)
    srp = np.linalg.norm(fields["solar_radiation_torque"], axis=1)
    if name == "create_lightsail2":
        assert np.all(drag > 1e-9) and np.all(srp > 1e-9)
    else:
        assert np.all(drag < 1e-18) and np.all(srp < 1e-18)
    assert np.all(np.linalg.norm(fields["gravity_gradient_torque"], axis=1) > 0.0)
    if name == "create_moveii_cubesat":
        # m x B with |m| ~ 0.047 A m^2 and |B| ~ 3e-5 T: order 1e-6 N m.
        assert np.all(np.linalg.norm(fields["magnetic_torque"], axis=1) > 1e-7)

    field_norm = np.linalg.norm(fields["magnetic_field"], axis=1)
    rate_norm = np.linalg.norm(fields["satellite_rate"], axis=1)
    n_mtm, n_gyro = _count(preset, Magnetometer), _count(preset, Gyroscope)
    for kind, n, norm in (("magnetometer", n_mtm, field_norm), ("gyroscope", n_gyro, rate_norm)):
        clean, reading = fields[f"{kind}_clean"], fields[f"{kind}_reading"]
        assert clean.shape[1] == reading.shape[1] == 3 * n
        valid = np.all(np.isfinite(clean), axis=1)
        assert valid.sum() >= 10
        assert np.all(np.isfinite(reading[valid]))
        for k in range(n):
            np.testing.assert_allclose(
                np.linalg.norm(clean[valid, 3 * k : 3 * k + 3], axis=1), norm[valid], rtol=1e-6
            )

    attitude = fields["satellite_attitude"]
    sun = fields["relative_sun_vector"]
    n_css = _count(preset, CoarseSunSensor)
    if n_css:
        # A clean photodiode reads k max(n . s, 0), with s the Sun direction
        # in sensor axes: s_sensor = C_mount C_attitude s_inertial. A cell
        # facing away from the Sun is outside its 90 deg field of view; the
        # C++ backend records it as unavailable (NaN), Python and Rust as 0.
        cells = [s for s in preset.satellite.adcs.sensors if type(s) is CoarseSunSensor]
        css, clean = fields["coarse_sun_sensor_reading"], fields["coarse_sun_sensor_clean"]
        assert css.shape[1] == clean.shape[1] == n_css
        lit_checked = 0
        for t in range(rows):
            s_body = quaternion_to_dcm(attitude[t]) @ (sun[t] / np.linalg.norm(sun[t]))
            for k, cell in enumerate(cells):
                c = cell.normal @ (quaternion_to_dcm(cell.orientation) @ s_body)
                if c > 1e-6:
                    assert clean[t, k] == pytest.approx(cell.sensitivity * c, abs=1e-9)
                    assert np.isfinite(css[t, k])
                    lit_checked += 1
                elif c < -1e-6:
                    assert clean[t, k] == 0.0 or np.isnan(clean[t, k])
        assert lit_checked >= rows
    n_tracker = _count(preset, AutonomousStarTracker)
    if n_tracker:
        # A clean tracker reports the inertial-to-sensor rotation, the mounting
        # rotation composed with the attitude. Compare as DCMs (sign-free).
        trackers = [s for s in preset.satellite.adcs.sensors if type(s) is AutonomousStarTracker]
        clean = fields["autonomous_star_tracker_clean"]
        assert clean.shape[1] == 4 * n_tracker
        earth_half_angle = np.arcsin(6_378_137.0 / RADIUS)
        for k, tracker in enumerate(trackers):
            # By hand: the boresight (sensor +Z) in inertial axes stays clear
            # of the Earth's disc and the Sun cone, so every row has a solution.
            for t in range(rows):
                boresight = (
                    quaternion_to_dcm(attitude[t]).T
                    @ quaternion_to_dcm(tracker.orientation).T
                    @ np.array([0.0, 0.0, 1.0])
                )
                sun_dir = sun[t] / np.linalg.norm(sun[t])
                assert np.arccos(boresight @ -SUN_DIRECTION) > earth_half_angle + 0.5
                assert np.arccos(boresight @ sun_dir) > tracker.fov_half_angle + 0.2
            q = clean[:, 4 * k : 4 * k + 4]
            valid = np.flatnonzero(np.all(np.isfinite(q), axis=1))
            assert valid.size == rows
            for t in valid:
                expected = quaternion_to_dcm(tracker.orientation) @ quaternion_to_dcm(attitude[t])
                np.testing.assert_allclose(quaternion_to_dcm(q[t]), expected, atol=1e-9)
    n_pair = _count(preset, CoarseSunSensorPair)
    if n_pair:
        pairs = [s for s in preset.satellite.adcs.sensors if isinstance(s, CoarseSunSensorPair)]
        clean = fields["coarse_sun_sensor_pair_clean"]
        assert clean.shape[1] == n_pair
        for t in np.flatnonzero(np.all(np.isfinite(clean), axis=1)):
            s_body = quaternion_to_dcm(fields["satellite_attitude"][t]) @ (sun[t] / np.linalg.norm(sun[t]))
            for k, pair in enumerate(pairs):
                c = pair.axis @ s_body
                expected = (pair.sensitivity[0] if c > 0.0 else pair.sensitivity[1]) * c
                assert clean[t, k] == pytest.approx(expected, abs=1e-9)
    wheels = len(preset.satellite.adcs.reaction_wheels)
    momenta = fields["satellite_wheel_momenta"]
    assert momenta.shape == (rows, wheels)
    assert np.all(np.isfinite(momenta))
