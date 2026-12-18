"""MEKF and EKF apply one tick's readings in sensor-list order.

The expected values come from an independent numpy MEKF/EKF written from the
textbook equations (the same filter as the conformance test
``conformance/hardware/ADCS_subsystem/test_mekf_ekf_first_tick.py``). Sensors
are listed gyro, star tracker, magnetometer and the prior is 0.1 rad off.
Applying the magnetometer before the tracker instead moves the one-tick
estimate by 1.28e-3 rad, so these tolerances separate the two orders.
"""

from typing import Any, cast

import numpy as np

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_ekf import (
    step as ekf_step,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf import (
    step as mekf_step,
    step_with_diagnostics as mekf_step_with_diagnostics,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
GYRO_ORIENTATION = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])
GYRO_CHOL = np.diag([1e-3, 1.5e-3, 2e-3])
GYRO_BIAS = np.array([0.001, -0.002, 0.0005])
MAG_ORIENTATION = np.array([np.cos(0.15), 0.0, 0.0, np.sin(0.15)])
MAG_CHOL = np.eye(3) * 1e-3
TRACKER_ORIENTATION = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])
TRACKER_CHOL = np.diag([2e-3, 2e-3, 3e-3])
FIELD = np.array([0.6, -0.3, 0.74])
REFERENCES = np.array([FIELD, np.zeros(3), np.zeros(3)])
PSD = np.eye(3) * 1e-6
DT = 0.1
Q0 = np.array([0.9376994914431197, 0.1815042670839172, -0.12176030238400204, 0.2700931201289684])
W0 = np.array([0.022, -0.028, 0.052])
# Readings are packed by sensor kind: gyro [0:3], magnetometer [3:6], tracker [6:10].
READINGS = np.array(
    [
        0.021, -0.03684179579068218, 0.04725520576449645,
        0.6238788249633964, -0.04992839233550095, 0.7783844598918224,
        0.9587113820413231, 0.17038712646171833, -0.00141304951309995, 0.2276811726331547,
    ]
)

MEKF_Q = [0.953773408946533, 0.14681956304177982, -0.0971238630766874, 0.24357186930306907]
MEKF_W = [0.020020532168558994, -0.029953195371176015, 0.050081752374022404]
MEKF_P_DIAG = [
    2.1009355668503086e-06,
    1.0200820492787865e-06,
    3.883220785193178e-06,
    9.9010782403378e-07,
    2.2169352925347747e-06,
    3.829884101645115e-06,
]
EKF_Q = [0.9537605285971003, 0.14684497734966417, -0.0971361540507271, 0.2436020818744986]
EKF_W = [0.020020532280159934, -0.029953195586628335, 0.050081751541525846]
EKF_P_DIAG = [
    1.1921933243277586e-07, 5.198099847818516e-07, 2.542252598022861e-07, 8.543871006678435e-07,
    9.90107824033846e-07, 2.2169352925355387e-06, 3.829884101647457e-06,
]


def _config() -> Any:
    sensors = [
        Gyroscope(np.zeros(3), GYRO_ORIENTATION, IDENTITY, 10.0, GYRO_CHOL @ GYRO_CHOL.T, GYRO_BIAS),
        AutonomousStarTracker(
            np.zeros(3), TRACKER_ORIENTATION, IDENTITY, 10.0, TRACKER_CHOL @ TRACKER_CHOL.T, np.zeros(3)
        ),
        Magnetometer(np.zeros(3), MAG_ORIENTATION, IDENTITY, 10.0, MAG_CHOL @ MAG_CHOL.T, np.zeros(3)),
    ]
    config = prepare_sensors(
        cast(Any, sensors),
        Environment(magnetic_field=cast(Any, object()), ephemeris=cast(Any, object())),
    )
    np.testing.assert_array_equal(config[9], [0, 6, 3])
    return config


def test_mekf_step_applies_sensors_in_list_order() -> None:
    p0 = np.diag([0.01] * 3 + [1e-4] * 3)
    q, w, p = mekf_step(Q0, W0, p0, PSD, DT, READINGS, _config(), REFERENCES)
    np.testing.assert_allclose(q, MEKF_Q, atol=1e-8)
    np.testing.assert_allclose(w, MEKF_W, atol=1e-10)
    np.testing.assert_allclose(np.diag(p), MEKF_P_DIAG, rtol=1e-6)


def test_mekf_step_with_diagnostics_applies_sensors_in_list_order() -> None:
    p0 = np.diag([0.01] * 3 + [1e-4] * 3)
    diagnostics = np.full(53, np.nan)
    q, w, p = mekf_step_with_diagnostics(
        Q0, W0, p0, PSD, DT, READINGS, _config(), 16 | 32, Q0, W0, diagnostics, REFERENCES
    )
    np.testing.assert_allclose(q, MEKF_Q, atol=1e-8)
    np.testing.assert_allclose(w, MEKF_W, atol=1e-10)
    np.testing.assert_allclose(np.diag(p), MEKF_P_DIAG, rtol=1e-6)
    assert np.all(np.isfinite(diagnostics[:12]))


def test_ekf_step_applies_sensors_in_list_order() -> None:
    p0 = np.diag([2.5e-3] * 4 + [1e-4] * 3)
    q, w, p = ekf_step(Q0, W0, p0, PSD, DT, READINGS, _config(), references=REFERENCES)
    np.testing.assert_allclose(q, EKF_Q, atol=1e-8)
    np.testing.assert_allclose(w, EKF_W, atol=1e-10)
    np.testing.assert_allclose(np.diag(p), EKF_P_DIAG, rtol=1e-6)
