"""The estimator receives relative vectors in metres, including in eclipse."""

import numpy as np
import pytest

from GenADCS import (
    CoarseSunSensor,
    DynamicsConfig,
    Environment,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.environment import DE421
from GenADCS.backends.python.environment.ephemeris import BODY_SUN
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    attitude_references,
    prepare_sensors,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    _prepare,
)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_attitude_references_keep_relative_sun_vector(sign: float) -> None:
    env = Environment(ephemeris=DE421())
    geometry = SatelliteGeometry(4.0, np.eye(3))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sensor = CoarseSunSensor(
        np.zeros(3), q, q, np.array([0.0, 0.0, 1.0]), 1.0, 2.0, 1e-6, 0.0, np.pi / 2
    )
    sat = Satellite(geometry)
    sat.adcs.sensors.append(sensor)
    runtime = _prepare(sat, env, DynamicsConfig())
    cfg = prepare_sensors([sensor], env)
    epoch = 2459000.5
    sun = 1000.0 * env.ephemeris.position(BODY_SUN, utc_jd_to_tdb_jd(epoch))
    position = sign * 7e6 * sun / np.linalg.norm(sun)
    out = attitude_references(position, epoch, runtime, cfg)
    np.testing.assert_allclose(out[1], sun - position, rtol=1e-13)
    np.testing.assert_array_equal(out[2], -position)
    assert out[3, 0] == (1.0 if sign > 0 else 0.0)
