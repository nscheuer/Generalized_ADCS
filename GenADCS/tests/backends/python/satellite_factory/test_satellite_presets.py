"""Preset spacecraft carry GenADCS 0.2.2's mass properties and part lists.

Ports the assertions of 0.2.2's ``testing/test_satellite/test_*_factory.py``
and ``test_factory_disturbances.py``. Expected numbers are copied by hand from
0.2.2 ``ADCS/satellite_factory/satellites/create_cubesats.py`` (cited as
``create_cubesats.py:line``). A 0.2.2 triad of single-axis channels is one 3.0
sensor, so 0.2.2 channel counts are divided by three for magnetometers and
gyroscopes.
"""

import numpy as np
import pytest

from GenADCS import DynamicsConfig, Satellite, satellite_factory
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    CoarseSunSensorPair,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.satellite_factory import SatellitePreset

BEAVERCUBE_J = np.array(
    [
        [0.03136490806, 5.88304e-05, -0.00671361357],
        [5.88304e-05, 0.03409127827, -0.00012334756],
        [-0.00671361357, -0.00012334756, 0.01004091997],
    ]
)  # create_cubesats.py:116-118

# name: (mass, J, COM, boresight, wheels, magnetorquers, magnetometers,
#        gyroscopes, coarse Sun sensors, Sun-sensor pairs, star trackers)
EXPECTED = {
    "create_beavercube1_cubesat": (  # create_cubesats.py:114-132
        4.0, BEAVERCUBE_J, np.zeros(3), [0, 1, 0], 0, 3, 1, 1, 0, 2, 0),
    "create_beavercube2_cubesat": (  # create_cubesats.py:433-468
        4.0, BEAVERCUBE_J, np.zeros(3), [0, 1, 0], 1, 3, 1, 1, 0, 2, 0),
    "create_3_3_beavercube2_cubesat": (  # create_cubesats.py:477-514
        4.0, BEAVERCUBE_J, np.zeros(3), [0, 1, 0], 3, 3, 1, 1, 0, 2, 0),
    "create_brite_austria": (  # create_cubesats.py:152-167
        6.9,
        np.array([[0.0465, -0.0007, 0.0004], [-0.0007, 0.0486, -0.0021], [0.0004, -0.0021, 0.0482]]),
        np.zeros(3), [0, 0, 1], 3, 3, 1, 1, 6, 0, 1),
    "create_lightsail2": (  # create_cubesats.py:188-205
        4.93,
        np.array([[3.79, -1.90e-4, -8.18e-4], [-1.90e-4, 3.79, 1.47e-3], [-8.18e-4, 1.47e-3, 7.33]]),
        np.array([0.00046, -0.00003, 0.13746]), [0, 0, 1], 1, 3, 2, 2, 5, 0, 0),
    "create_estcube1_cubesat": (  # create_cubesats.py:231-268
        1.048,
        1e-3 * np.array([[1.813, 0.024, 0.042], [0.024, 1.963, 0.029], [0.042, 0.029, 1.796]]),
        np.zeros(3), [0, 0, 1], 0, 3, 2, 4, 12, 0, 0),
    "create_moveii_cubesat": (  # create_cubesats.py:294-328
        1.2, np.diag([0.00297, 0.00330, 0.00320]), np.zeros(3), [0, 0, 1], 0, 3, 6, 6, 5, 0, 0),
    "create_rax1_cubesat": (  # create_cubesats.py:337, 383, 408
        2.8, 1e-2 * np.diag([2.91058, 2.91058, 0.59261]), np.zeros(3), [0, 0, 1], 0, 0, 2, 1, 9, 0, 0),
    "create_rax2_cubesat": (  # create_cubesats.py:337, 383, 428
        2.9, 1e-2 * np.diag([2.91058, 2.91058, 0.59261]), np.zeros(3), [0, 0, 1], 0, 0, 2, 1, 17, 0, 0),
}


def _count(preset: SatellitePreset, kind: type) -> int:
    return sum(type(s) is kind for s in preset.satellite.adcs.sensors)


@pytest.mark.parametrize("name", EXPECTED)
def test_preset_mass_properties_and_parts(name: str) -> None:
    mass, J, com, boresight, n_rw, n_mtq, n_mtm, n_gyro, n_css, n_pair, n_st = EXPECTED[name]
    preset = getattr(satellite_factory, name)()
    assert isinstance(preset, SatellitePreset)
    assert isinstance(preset.satellite, Satellite)
    geometry = preset.satellite.geometry
    assert geometry.mass == mass
    np.testing.assert_array_equal(geometry.inertia, J)
    np.testing.assert_array_equal(geometry.center_of_mass, com)
    np.testing.assert_array_equal(preset.boresight, boresight)
    adcs = preset.satellite.adcs
    assert len(adcs.reaction_wheels) == n_rw
    assert len(adcs.magnetorquers) == n_mtq
    assert _count(preset, Magnetometer) == n_mtm
    assert _count(preset, Gyroscope) == n_gyro
    assert _count(preset, CoarseSunSensor) == n_css
    assert _count(preset, CoarseSunSensorPair) == n_pair
    assert _count(preset, AutonomousStarTracker) == n_st
    assert len(adcs.sensors) == n_mtm + n_gyro + n_css + n_pair + n_st


@pytest.mark.parametrize("name", EXPECTED)
def test_preset_torques_are_gg_drag_srp(name: str) -> None:
    # create_cubesats.py:76-78: [GG, Drag, SRP]; MOVE-II adds a dipole (:326).
    preset = getattr(satellite_factory, name)()
    kinds = [type(t) for t in preset.torques]
    expected = [StaticGravityGradientModel, ProjectedAreaDragTorqueModel, ProjectedAreaSRPTorqueModel]
    if name == "create_moveii_cubesat":
        expected.append(StaticResidualDipoleModel)
    assert kinds == expected
    dynamics = preset.dynamics()
    assert isinstance(dynamics, DynamicsConfig)
    assert dynamics.torques == preset.torques and dynamics.forces == []
    np.testing.assert_array_equal(preset.torques[0].inertia_b, preset.satellite.geometry.inertia)


def test_moveii_residual_dipole_and_triad_biases() -> None:
    preset = satellite_factory.create_moveii_cubesat()
    np.testing.assert_array_equal(preset.torques[3].dipole_b, [-0.001, 0.012, -0.045])  # :325
    for sensor in preset.satellite.adcs.sensors:
        if isinstance(sensor, Gyroscope):
            np.testing.assert_allclose(sensor.bias, [1.75e-3, 3.49e-3, -1.75e-3])
        if isinstance(sensor, Magnetometer):
            np.testing.assert_allclose(sensor.bias, [2.0e-6, -3.0e-6, 3.0e-6])
        if isinstance(sensor, CoarseSunSensor):
            assert sensor.bias == 0.0
    # create_cubesats.py:309: +X, +Y, +Z, -X, -Y (no -Z panel).
    normals = [s.normal for s in preset.satellite.adcs.sensors if isinstance(s, CoarseSunSensor)]
    np.testing.assert_array_equal(normals, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def test_estcube1_sun_sensor_layout() -> None:
    # create_cubesats.py:250: each of +-X, +-Y, +-Z twice.
    preset = satellite_factory.create_estcube1_cubesat(rng=0)
    normals = [s.normal for s in preset.satellite.adcs.sensors if isinstance(s, CoarseSunSensor)]
    expected = np.repeat(np.vstack((np.eye(3), -np.eye(3))), 2, axis=0)
    np.testing.assert_array_equal(normals, expected)


def test_lightsail2_geometry_has_bus_and_sail() -> None:
    panels = satellite_factory.create_lightsail2().satellite.geometry.panels
    assert len(panels) == 6 + 8  # create_cubesats.py:94, 105-109
    sail_area = sum(p.dimensions[0] * p.dimensions[1] for p in panels[6:])
    assert sail_area == pytest.approx(64.0)  # 32 m^2 on each side


def test_rax_sun_sensor_tables() -> None:
    rax1 = satellite_factory.create_rax1_cubesat(rng=0).satellite.adcs.sensors
    normals = [s.normal for s in rax1 if isinstance(s, CoarseSunSensor)]
    # create_cubesats.py:342-345: az/el (0,0), (180,0), (90,0), (270,0), 3x up, 2x down.
    np.testing.assert_allclose(
        normals,
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]] + [[0, 0, 1]] * 3 + [[0, 0, -1]] * 2,
        atol=1e-15,
    )
    assert all(s.sensitivity == 3.0 for s in rax1 if isinstance(s, CoarseSunSensor))


@pytest.mark.parametrize("name", EXPECTED)
def test_estimated_flag_sets_estimate_bias(name: str) -> None:
    plain = getattr(satellite_factory, name)()
    estimated = getattr(satellite_factory, name)(estimated=True)
    assert not any(s.estimate_bias for s in plain.satellite.adcs.sensors)
    assert [type(s) for s in estimated.satellite.adcs.sensors] == [
        type(s) for s in plain.satellite.adcs.sensors
    ]
    for sensor in estimated.satellite.adcs.sensors:
        assert sensor.estimate_bias == (not isinstance(sensor, AutonomousStarTracker))


@pytest.mark.parametrize("filter_type", [AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF])
def test_brite_estimates_biases_and_keeps_tracker(filter_type: type) -> None:
    satellite = satellite_factory.create_brite_austria(estimated=True).satellite
    sensors = satellite.adcs.sensors
    tracker = next(s for s in sensors if isinstance(s, AutonomousStarTracker))
    arcsec = np.pi / (180.0 * 3600.0)
    np.testing.assert_allclose(tracker.noise, np.diag([10.0, 10.0, 50.0]) ** 2 * arcsec**2)
    # Six attitude/rate states, three gyro and three magnetometer biases,
    # and one bias for each of six photodiodes. The tracker has no bias.
    estimator = filter_type(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(18), 1e-6)
    state, _, _, bias_map, _ = estimator.build_augmented_config(sensors, satellite.geometry.inertia)
    assert state.shape == (12,)
    np.testing.assert_array_equal(bias_map[sensors.index(tracker)], [-1, -1])


@pytest.mark.parametrize(
    "first, second",
    [
        ("create_beavercube1_cubesat", "create_beavercube2_cubesat"),
        ("create_beavercube2_cubesat", "create_3_3_beavercube2_cubesat"),
        ("create_rax1_cubesat", "create_rax2_cubesat"),
    ],
)
def test_preset_inertias_are_independent(first: str, second: str) -> None:
    perturbed = getattr(satellite_factory, first)()
    factory = getattr(satellite_factory, second)
    existing = factory()
    perturbed.satellite.geometry.inertia[0, 0] *= 1.1
    for preset in (existing, factory()):
        np.testing.assert_array_equal(preset.satellite.geometry.inertia, EXPECTED[second][1])
        np.testing.assert_array_equal(preset.torques[0].inertia_b, EXPECTED[second][1])


@pytest.mark.parametrize("name", ["create_beavercube2_cubesat", "create_3_3_beavercube2_cubesat"])
def test_beavercube2_without_biases(name: str) -> None:
    # create_cubesats.py:438-453: include_biases=False gives Bias() everywhere
    # and turns bias estimation off.
    preset = getattr(satellite_factory, name)(estimated=True, include_biases=False)
    adcs = preset.satellite.adcs
    assert all(w.bias == 0.0 for w in adcs.reaction_wheels)
    assert all(m.bias == 0.0 for m in adcs.magnetorquers)
    for sensor in adcs.sensors:
        np.testing.assert_array_equal(sensor.bias, 0.0)
        assert not sensor.estimate_bias
    wheel_axes = [w.orientation for w in adcs.reaction_wheels]
    expected = [(0.0, 0.0, 1.0)] if name == "create_beavercube2_cubesat" else [tuple(r) for r in np.eye(3)]
    assert wheel_axes == expected  # create_cubesats.py:444, 488-490


@pytest.mark.parametrize(
    "name",
    ["create_beavercube1_cubesat", "create_beavercube2_cubesat", "create_estcube1_cubesat", "create_rax2_cubesat"],
)
def test_seed_reproduces_random_biases(name: str) -> None:
    def biases(preset: SatellitePreset) -> list:
        adcs = preset.satellite.adcs
        return [np.atleast_1d(s.bias) for s in adcs.sensors] + [w.bias for w in adcs.reaction_wheels]

    first = biases(getattr(satellite_factory, name)(rng=42))
    again = biases(getattr(satellite_factory, name)(rng=np.random.default_rng(42)))
    other = biases(getattr(satellite_factory, name)(rng=43))
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other, strict=True))


def test_package_exports_match_022_names() -> None:
    # ADCS/satellite_factory/__init__.py:13-23 and sensors/actuators __all__.
    for name in EXPECTED:
        assert name in satellite_factory.__all__
    assert len(satellite_factory.actuators.__all__) == 8
    assert len(satellite_factory.sensors.__all__) == 28 + 1  # plus create_pumpkinspace_GPSRM1
    assert satellite_factory.box_geometry is not None
