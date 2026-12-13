"""Part presets carry GenADCS 0.2.2's numbers.

Every expected value is copied by hand from the 0.2.2 source and cited as
``file:line`` under ``ADCS/satellite_factory/``; derived values (unit
conversions, sin() noise floors, the Sinclair inertia) are worked by hand.
A 0.2.2 single-axis channel ``std_noise = s`` becomes a diagonal 3.0
covariance entry ``s**2``.
"""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    AutonomousStarTracker,
    CoarseSunSensor,
    CoarseSunSensorPair,
    FineEarthSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.satellite_factory import actuators, sensors
from GenADCS.backends.python.satellite_factory._common import (
    axes_from_az_el_deg,
    boresight_mounting,
    triad_mountings,
)

DEG = np.pi / 180.0
ARCSEC = np.pi / 648000.0


def _std(sensor) -> np.ndarray:
    return np.sqrt(np.diag(sensor.noise))


# --- magnetorquers (actuators/create_cubesat_MTQ.py) -----------------------


@pytest.mark.parametrize(
    ("factory", "dipole"),
    [
        ("create_isis_magnetorquer_board", 0.2),  # create_cubesat_MTQ.py:29
        ("create_gnb_air_core_magnetorquers", 0.12),  # create_cubesat_MTQ.py:54
        ("create_stras_space_torque_rods", 1.0),  # create_cubesat_MTQ.py:79
        ("create_estcube1_magnetorquers", 0.1),  # create_cubesat_MTQ.py:112
        ("create_moveii_pcb_magnetorquers", 0.10),  # create_cubesat_MTQ.py:152
    ],
)
def test_magnetorquer_dipoles_axes_and_zero_errors(factory: str, dipole: float) -> None:
    mtqs = getattr(actuators, factory)()
    assert len(mtqs) == 3
    for j, mtq in enumerate(mtqs):
        assert mtq.max_dipole == dipole
        assert mtq.orientation == tuple(np.eye(3)[j])
        # ISIS bias and noise are overwritten to zero (create_cubesat_MTQ.py:20,
        # 22, 27); the others default to Bias()/Noise() (zero).
        assert (mtq.bias, mtq.noise) == (0.0, 0.0)


def test_magnetorquer_overrides_take_022_bias_objects() -> None:
    mtqs = actuators.create_gnb_air_core_magnetorquers(
        bias=[Bias(1e-3), 0.0, Bias(-2e-3)], noise=[1e-4, 0.0, 0.0]
    )
    assert [m.bias for m in mtqs] == [1e-3, 0.0, -2e-3]
    assert mtqs[0].noise == 1e-4


# --- reaction wheels (actuators/create_cubesat_RW.py) ----------------------


def test_cubewheel_smallplus() -> None:
    rw = actuators.create_cubewheel_smallplus_rw()
    # create_cubesat_RW.py:28-31 max torque 0.0023, J 5.7e-6, h_max 0.0036.
    assert (rw.max_torque, rw.rotational_inertia, rw.max_momentum) == (0.0023, 5.7e-6, 0.0036)
    # 0.2.2's torque bias N(0, 3e-7) and noise 1e-6 (:16, :21) wait for plant
    # support in 3.0, which rejects nonzero wheel bias or noise; both are zero.
    assert (rw.bias, rw.noise) == (0.0, 0.0)
    assert rw.orientation == (1.0, 0.0, 0.0)
    assert actuators.create_cubewheel_smallplus_rw(bias=Bias(2e-7), noise=1e-6).bias == 2e-7


def test_sfl_wheels() -> None:
    rws = actuators.create_sfl_reaction_wheels()
    assert len(rws) == 3
    for j, rw in enumerate(rws):
        # create_cubesat_RW.py:65-68
        assert (rw.max_torque, rw.rotational_inertia, rw.max_momentum) == (0.002, 5.12e-5, 0.030)
        assert rw.orientation == tuple(np.eye(3)[j])
        assert (rw.bias, rw.noise) == (0.0, 0.0)


def test_sinclair_wheel_inertia_from_momentum_and_speed() -> None:
    rw = actuators.create_sinclair_interplanetary_momentum_wheel()
    # create_cubesat_RW.py:106-109: 5e-3 N m, 0.06 N m s at 5920 rpm.
    # J = 0.06 / (5920 * 2 pi / 60) = 0.06 / 619.94 = 9.678e-5 kg m^2.
    assert rw.rotational_inertia == pytest.approx(9.6783e-5, rel=1e-4)
    assert (rw.max_torque, rw.max_momentum) == (5e-3, 0.06)
    assert rw.orientation == (0.0, 1.0, 0.0)


# --- magnetometers (sensors/create_cubesat_MTM.py) -------------------------


def test_isis_magnetometer() -> None:
    (mtm,) = sensors.create_isis_magnetometer(rng=5)
    assert isinstance(mtm, Magnetometer)
    np.testing.assert_allclose(_std(mtm), 3e-7)  # create_cubesat_MTM.py:38
    np.testing.assert_allclose(mtm.bias_model.std_bias, 1e-9)  # :34
    # :33 random unit vector times U(1e-9, 1e-7)
    assert 1e-9 <= np.linalg.norm(mtm.bias) <= 1e-7
    np.testing.assert_array_equal(mtm.orientation, [1.0, 0.0, 0.0, 0.0])


def test_gnb_magnetometer() -> None:
    (mtm,) = sensors.create_gnb_magnetometer()
    np.testing.assert_allclose(_std(mtm), 2.0e-7)  # create_cubesat_MTM.py:65
    np.testing.assert_allclose(mtm.bias_model.bounds[1], 4.0e-6)  # :61
    np.testing.assert_allclose(mtm.bias_model.bounds[0], -4.0e-6)
    np.testing.assert_allclose(mtm.bias_model.std_bias, 1.0e-9)  # :62
    np.testing.assert_array_equal(mtm.bias, 0.0)


def test_honeywell_lightsail2_is_two_triads() -> None:
    mtms = sensors.create_honeywell_lightsail2_magnetometers()
    assert len(mtms) == 2  # create_cubesat_MTM.py:85, two stacked eye(3)
    for mtm in mtms:
        np.testing.assert_allclose(_std(mtm), 0.2e-6)  # :90
        np.testing.assert_array_equal(mtm.bias, 0.0)


def test_adis16405_magnetometer() -> None:
    (mtm,) = sensors.create_adis16405_magnetometers(rng=7)
    np.testing.assert_allclose(_std(mtm), 125e-9)  # create_cubesat_MTM.py:122
    # :119 bias ~ N(0, 400e-9) per channel.
    np.testing.assert_allclose(mtm.bias, np.random.default_rng(7).normal(0.0, 400e-9, 3))
    np.testing.assert_array_equal(mtm.bias_model.std_bias, 0.0)


def test_micromag3_magnetometer() -> None:
    (mtm,) = sensors.create_micromag3_magnetometers()
    np.testing.assert_allclose(_std(mtm), 100e-9)  # create_cubesat_MTM.py:154
    np.testing.assert_array_equal(mtm.bias, 0.0)


def test_bmx055_magnetometer() -> None:
    (mtm,) = sensors.create_bmx055_magnetometers()
    np.testing.assert_allclose(mtm.bias, [2.0e-6, -3.0e-6, 3.0e-6])  # create_cubesat_MTM.py:187
    np.testing.assert_allclose(_std(mtm), 5.0e-7)  # :190


def test_hmc5883l_magnetometer() -> None:
    (mtm,) = sensors.create_hmc5883l_magnetometers(rng=2)
    # create_cubesat_MTM.py:228-229: 50e-6 * sin(1.6 deg) = 1.3961e-6 T.
    np.testing.assert_allclose(_std(mtm), 1.3961e-6, rtol=1e-4)
    # :224-226 bias U(+-2400e-9), bounded.
    np.testing.assert_allclose(mtm.bias, np.random.default_rng(2).uniform(-2400e-9, 2400e-9, 3))
    np.testing.assert_allclose(mtm.bias_model.bounds[1], 2400e-9)


# --- gyroscopes (sensors/create_cubesat_gyro.py) ----------------------------


def test_icm20948() -> None:
    (gyro,) = sensors.create_ICM20948_IMU(rng=1)
    assert isinstance(gyro, Gyroscope)
    np.testing.assert_allclose(_std(gyro), 0.03 * DEG)  # create_cubesat_gyro.py:35
    np.testing.assert_allclose(gyro.bias_model.std_bias, 0.0004 * DEG)  # :31
    assert 0.01 * DEG <= np.linalg.norm(gyro.bias) <= 0.2 * DEG  # :30


def test_gnb_rate_sensors() -> None:
    (gyro,) = sensors.create_gnb_rate_sensors()
    np.testing.assert_allclose(_std(gyro), 0.05 * DEG)  # create_cubesat_gyro.py:61
    np.testing.assert_allclose(gyro.bias_model.bounds[1], 0.2 * DEG)  # :57
    np.testing.assert_allclose(gyro.bias_model.std_bias, 0.0004 * DEG)  # :58


def test_lightsail2_gyros() -> None:
    (pib,) = sensors.create_analog_devices_pib_gyros()
    # create_cubesat_gyro.py:81 and :84
    np.testing.assert_allclose(pib.bias, np.array([0.47837, 0.14098, 0.043055]) * DEG)
    np.testing.assert_allclose(_std(pib), 0.27 * DEG)
    (intrepid,) = sensors.create_intrepid_mainboard_gyros()
    np.testing.assert_allclose(_std(intrepid), 1.0 * DEG)  # :108
    np.testing.assert_array_equal(intrepid.bias, 0.0)


def test_adis16405_gyros() -> None:
    (gyro,) = sensors.create_adis16405_gyros(rng=4)
    turn_on = np.random.default_rng(4).normal(0.0, 3.0 * DEG, 3)  # create_cubesat_gyro.py:145-147
    np.testing.assert_allclose(gyro.bias, turn_on)
    np.testing.assert_allclose(gyro.bias_model.std_bias, 3.14e-5)  # :151
    np.testing.assert_allclose(gyro.bias_model.bounds[1] - turn_on, 0.007 * DEG)  # :146,152
    np.testing.assert_allclose(_std(gyro), 0.9 * DEG)  # :157


def test_bmx055_and_itg3200_gyros() -> None:
    (bmx,) = sensors.create_bmx055_gyros()
    np.testing.assert_allclose(bmx.bias, [1.75e-3, 3.49e-3, -1.75e-3])  # create_cubesat_gyro.py:191
    np.testing.assert_allclose(_std(bmx), 8.727e-4)  # :194
    (itg,) = sensors.create_itg3200_gyros(rng=9)
    np.testing.assert_allclose(_std(itg), 1.8 * DEG)  # :230
    np.testing.assert_allclose(itg.bias, np.random.default_rng(9).uniform(-0.5 * DEG, 0.5 * DEG, 3))
    np.testing.assert_allclose(itg.bias_model.bounds[1], 0.5 * DEG)  # :226


# --- Sun sensors (sensors/create_cubesat_sunpair.py) ------------------------


def test_clydespace_array_is_one_pair() -> None:
    (pair,) = sensors.create_Clydespace_3U_array(np.array([0.0, 1.0, 0.0]), rng=6)
    assert isinstance(pair, CoarseSunSensorPair)
    np.testing.assert_allclose(pair.sensitivity, [0.3, 0.3])  # create_cubesat_sunpair.py:31,41
    assert pair.noise_variance == pytest.approx((0.001 * 0.3) ** 2)  # :38
    assert pair.bias == pytest.approx(np.random.default_rng(6).uniform(0.0, 0.2) * 0.3)  # :33
    np.testing.assert_allclose(pair.bias_model.std_bias, 0.00001 * 0.3)  # :34
    np.testing.assert_allclose(pair.axis, [0.0, 1.0, 0.0])


@pytest.mark.parametrize(
    ("factory", "count", "sensitivity", "std"),
    [
        ("create_gnb_sun_sensors", 6, 1.0, 0.017452406),  # sunpair.py:64, sin(1 deg)
        ("create_elmos_sun_sensors", 5, 1.0, 0.087155743),  # sunpair.py:102, sin(5 deg)
        ("create_nano_iss60_sun_sensors", 1, 1.0, 1.0471973e-3),  # sunpair.py:236, sin(0.06 deg)
        ("create_osram_sfh2430_sun_sensors", 1, 3.0, 0.05),  # sunpair.py:196,199
    ],
)
def test_coarse_sun_sensor_noise_and_gain(factory: str, count: int, sensitivity: float, std: float) -> None:
    suns = getattr(sensors, factory)()
    assert len(suns) == count
    for sun in suns:
        assert isinstance(sun, CoarseSunSensor)
        assert sun.sensitivity == sensitivity
        assert np.sqrt(sun.noise_variance) == pytest.approx(std, rel=1e-7)
        assert sun.fov_half_angle == pytest.approx(np.pi / 2)
        assert sun.saturation_value == 2.0 * sensitivity
        assert sun.bias == 0.0


def test_elmos_default_axes() -> None:
    # create_cubesat_sunpair.py:91-97
    normals = [sun.normal for sun in sensors.create_elmos_sun_sensors()]
    np.testing.assert_array_equal(normals, [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1]])


def test_hamamatsu_s3931() -> None:
    (sun,) = sensors.create_hamamatsu_s3931_sun_sensors(rng=8)
    bound = 0.017452406  # create_cubesat_sunpair.py:142, sin(1 deg)
    assert np.sqrt(sun.noise_variance) == pytest.approx(0.021814885, rel=1e-7)  # :146, sin(1.25 deg)
    assert sun.bias == pytest.approx(np.random.default_rng(8).uniform(-bound, bound), rel=1e-7)
    np.testing.assert_allclose(sun.bias_model.bounds[1], bound, rtol=1e-7)


def test_az_el_axes_by_hand() -> None:
    # (cos e cos a, cos e sin a, sin e): az 90 el 0 is +Y, el 90 is +Z,
    # az 17 el -10 is (0.98481 * 0.95630, 0.98481 * 0.29237, -0.17365).
    axes = axes_from_az_el_deg([[0, 0], [180, 0], [90, 0], [0, 90], [0, -90], [17, -10]])
    np.testing.assert_allclose(
        axes,
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0.941776, 0.287930, -0.173648]],
        atol=1e-6,
    )
    suns = sensors.create_osram_sfh2430_sun_sensors(az_el_deg=[[90, 0], [0, -90]])
    np.testing.assert_allclose([s.normal for s in suns], [[0, 1, 0], [0, 0, -1]], atol=1e-15)


# --- star trackers and horizon sensors -------------------------------------


@pytest.mark.parametrize(
    ("factory", "cross", "roll", "exclusion"),
    [
        ("create_aeroastro_mst", 10.0, 50.0, 30.0),  # create_star_tracker.py:40-41,50
        ("create_bct_nst", 6.0, 40.0, 45.0),  # create_star_tracker.py:55-56,62
        ("create_terma_t1", 2.0, 15.0, 30.0),  # create_star_tracker.py:67-68,74
        ("create_generic_star_tracker", 10.0, 50.0, 35.0),  # create_star_tracker.py:79-82
        # Quaternion trackers: 0.2.2 component noise s is a 2 s rotation angle.
        ("create_bct_nst_quaternion", 12.0, 12.0, 45.0),  # create_star_tracker.py:112,121
        ("create_generic_star_tracker_quaternion", 20.0, 20.0, 35.0),  # :127,129
    ],
)
def test_star_trackers(factory: str, cross: float, roll: float, exclusion: float) -> None:
    tracker = getattr(sensors, factory)()
    assert isinstance(tracker, AutonomousStarTracker)
    np.testing.assert_allclose(
        tracker.noise, np.diag([cross, cross, roll]) ** 2 * ARCSEC**2, rtol=1e-12
    )
    assert tracker.fov_half_angle == pytest.approx(exclusion * DEG)
    np.testing.assert_array_equal(tracker.orientation, [1.0, 0.0, 0.0, 0.0])


def test_star_tracker_positional_calls_keep_022_meaning() -> None:
    # create_star_tracker.py:77-82 and :125-130 order the arguments as
    # (boresight, cross, roll, fov_deg, sun_exclusion_deg) and
    # (boresight, noise, fov_deg, sun_exclusion_deg, min_stars).
    b = np.array([0.0, 0.0, 1.0])
    vector = sensors.create_generic_star_tracker(b, 8.0, 40.0, 15.0, 25.0)
    assert vector.fov_half_angle == pytest.approx(25.0 * DEG)
    np.testing.assert_allclose(
        vector.noise, np.diag([8.0, 8.0, 40.0]) ** 2 * ARCSEC**2, rtol=1e-12
    )
    quaternion = sensors.create_generic_star_tracker_quaternion(b, 5.0, 20.0, 40.0, 3)
    assert quaternion.fov_half_angle == pytest.approx(40.0 * DEG)
    np.testing.assert_allclose(quaternion.noise, np.eye(3) * (10.0 * ARCSEC) ** 2, rtol=1e-12)
    # create_star_tracker.py:20-25: (boresight, bias, anisotropic_noise, ...).
    cov = np.diag([1e-10, 2e-10, 3e-10])
    mst = sensors.create_aeroastro_mst(b, None, cov)
    np.testing.assert_allclose(mst.noise, cov)
    with pytest.raises(ValueError, match="no bias"):
        sensors.create_aeroastro_mst(b, np.zeros(3))
    with pytest.raises(ValueError, match="no bias states"):
        sensors.create_aeroastro_mst(estimate_bias=True)


def test_satellite_factory_import_path() -> None:
    import GenADCS
    from GenADCS import satellite_factory
    from GenADCS.backends.python.satellite_factory import create_brite_austria
    from GenADCS.backends.python.satellite_factory.actuators import (
        create_cubewheel_smallplus_rw,
    )
    from GenADCS.backends.python.satellite_factory.satellites import create_beavercube1_cubesat
    from GenADCS.backends.python.satellite_factory.sensors import create_bct_nst

    assert create_brite_austria is satellite_factory.create_brite_austria
    assert create_beavercube1_cubesat is satellite_factory.create_beavercube1_cubesat
    assert create_cubewheel_smallplus_rw is satellite_factory.actuators.create_cubewheel_smallplus_rw
    assert create_bct_nst is sensors.create_bct_nst
    assert GenADCS.satellite_factory is satellite_factory
    # Differs from 0.2.2: no GenADCS.satellite_factory submodule alias, so the
    # 0.2.2-style dotted import fails.
    with pytest.raises(ModuleNotFoundError):
        import_module("GenADCS.satellite_factory")
    with pytest.raises(ModuleNotFoundError):
        import_module("GenADCS.satellite_factory.sensors")


def test_horizon_sensors() -> None:
    generic = sensors.create_generic_earth_horizon()
    assert isinstance(generic, FineEarthSensor)
    # create_earth_horizon.py:16-18: nadir boresight, 90 deg, 0.5 deg.
    np.testing.assert_allclose(generic.noise, np.eye(2) * (0.5 * DEG) ** 2)
    np.testing.assert_allclose(generic.fov_half_angles, [90 * DEG, 90 * DEG])
    irst = sensors.create_irst_horizon_sensor()
    np.testing.assert_allclose(irst.noise, np.eye(2) * (0.25 * DEG) ** 2)  # :60
    np.testing.assert_allclose(irst.fov_half_angles, [60 * DEG, 60 * DEG])  # :67


def test_gnss_receiver() -> None:
    (gnss,) = sensors.create_pumpkinspace_GPSRM1(rng=11)
    assert isinstance(gnss, GNSS)
    np.testing.assert_allclose(gnss.noise, np.eye(6) * 0.01)  # create_cubesat_GPS.py:34-35 (0.1 m, m/s)
    # :28-29 random walks 0.01 (position) and 1e-4 (velocity)
    np.testing.assert_allclose(gnss.bias_model.std_bias, [0.01] * 3 + [1e-4] * 3)
    # :25-26 draw bias magnitudes U(1, 10) and U(0.1, 1). 0.2.2's GPS worked
    # in km and km/s in ECEF; the port reads the same numbers as m and m/s in
    # the inertial frame (a labelled difference from 0.2.2).
    assert 1.0 <= np.linalg.norm(gnss.bias[:3]) <= 10.0
    assert 0.1 <= np.linalg.norm(gnss.bias[3:]) <= 1.0


# --- mounting conventions ---------------------------------------------------


@pytest.mark.parametrize(
    "boresight",
    [[0, 0, 1], [0, 0, -1], [0, 1, 0], [1, 0, 0], [1, 1, 1], [-1, 0.2, -0.3]],
)
def test_boresight_mounting_turns_boresight_onto_sensor_z(boresight: list) -> None:
    b = np.asarray(boresight, dtype=float)
    b /= np.linalg.norm(b)
    q = boresight_mounting(b)
    # 3.0 sensors read quaternion_to_dcm(orientation) @ v_body.
    np.testing.assert_allclose(quaternion_to_dcm(q) @ b, [0.0, 0.0, 1.0], atol=1e-14)


def test_nadir_mounting_is_a_half_turn_about_x() -> None:
    # Hand-built DCM of 180 deg about x: diag(1, -1, -1).
    np.testing.assert_allclose(
        quaternion_to_dcm(boresight_mounting([0, 0, -1])), np.diag([1.0, -1.0, -1.0]), atol=1e-15
    )


def test_triad_mounting_rows_are_sensor_axes() -> None:
    # Sensor x = body y, sensor y = body z, sensor z = body x (a right-handed cycle).
    rows = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    (q,) = triad_mountings(rows)
    np.testing.assert_allclose(quaternion_to_dcm(q), rows, atol=1e-15)
    gyro, = sensors.create_gnb_rate_sensors(axes=rows)
    np.testing.assert_allclose(gyro.orientation, q)
    with pytest.raises(ValueError, match="orthonormal"):
        triad_mountings(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]))
    with pytest.raises(ValueError, match="triads"):
        triad_mountings(np.eye(3)[:2])


def test_bias_overrides_one_entry_per_sensor() -> None:
    (mtm,) = sensors.create_isis_magnetometer(bias=np.array([1e-8, 0.0, -1e-8]))
    np.testing.assert_allclose(mtm.bias, [1e-8, 0.0, -1e-8])
    pair = sensors.create_honeywell_lightsail2_magnetometers(bias=[np.zeros(3), Bias(np.ones(3) * 1e-9)])
    np.testing.assert_allclose(pair[1].bias, 1e-9)
    with pytest.raises(ValueError, match="one entry per sensor"):
        sensors.create_honeywell_lightsail2_magnetometers(bias=[np.zeros(3)])
