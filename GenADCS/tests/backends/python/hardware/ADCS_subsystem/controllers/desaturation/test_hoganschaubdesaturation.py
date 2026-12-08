"""Tests for HoganSchaubManagement desaturation."""

import numpy as np
import pytest

from GenADCS.backends.python.environment import Earth, Environment, IGRF14
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.desaturation import (
    HoganSchaubManagement,
    NoDesaturation,
    hogan_schaub_mtq_dump,
    hogan_schaub_u0,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _mag_config():
    mag = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-12, np.zeros(3))
    return prepare_sensors([mag], Environment(planetary_body=Earth(), magnetic_field=IGRF14()))


def test_hogan_schaub_validation_and_u0() -> None:
    with pytest.raises(ValueError):
        HoganSchaubManagement(gain=0.0)
    with pytest.raises(ValueError):
        HoganSchaubManagement(gain=0.5, target_momentum=float("nan"))

    hs = HoganSchaubManagement(gain=0.5, target_momentum=0.1, mtq_gain=0.2)
    assert not hs.per_wheel
    assert isinstance(hs.target_momentum, float)
    assert np.allclose(hs.to_params(), [0.5, 0.1, 0.2])
    assert np.allclose(NoDesaturation().to_params(), [0.0, 0.0, 0.0])

    u0 = hogan_schaub_u0(np.array([0.3, -0.1, 0.1]), 0.5, 0.1)
    assert np.allclose(u0, [0.1, -0.1, 0.0])


@pytest.mark.parametrize(
    "bad",
    ([0.1, float("nan"), 0.0], [0.1, float("inf")], [], [[0.1, 0.2]]),
)
def test_per_wheel_target_validation(bad) -> None:
    with pytest.raises(ValueError):
        HoganSchaubManagement(gain=0.5, target_momentum=bad)


def test_per_wheel_target_vector() -> None:
    t = [0.1, -0.2, 0.0, 0.05]
    hs = HoganSchaubManagement(gain=0.5, target_momentum=t, mtq_gain=0.2)
    assert hs.per_wheel
    np.testing.assert_array_equal(hs.target_momentum, t)
    assert np.isnan(hs.to_params()[1])
    np.testing.assert_array_equal(hs.target_vector(4), t)
    with pytest.raises(ValueError, match="4 entries"):
        hs.target_vector(3)
    # A 0-d array counts as a scalar and broadcasts; NoDesaturation gives zeros.
    scalar = HoganSchaubManagement(gain=0.5, target_momentum=np.float64(0.02))
    assert not scalar.per_wheel
    np.testing.assert_array_equal(scalar.target_vector(4), [0.02] * 4)
    np.testing.assert_array_equal(NoDesaturation().target_vector(3), np.zeros(3))


def test_per_wheel_u0() -> None:
    # u_0 = k (h - h*) = 0.5 * ([0.3, -0.1, 0.1, 0.05] - [0.1, -0.2, 0, 0.05]).
    u0 = hogan_schaub_u0(
        np.array([0.3, -0.1, 0.1, 0.05]), 0.5, np.array([0.1, -0.2, 0.0, 0.05])
    )
    np.testing.assert_allclose(u0, [0.1, 0.05, 0.05, 0.0], rtol=0.0, atol=1e-15)


def test_per_wheel_mtq_dump() -> None:
    # Three orthogonal wheels: H_err = h - t = [0.2, 0.1, 0.1].
    # B = [0, 0, 2e-5]: H_err x B = [2e-6, -4e-6, 0], |B|^2 = 4e-10,
    # m = 2e-6 / 4e-10 * [2e-6, -4e-6, 0] = [0.01, -0.02, 0].
    dipole = np.zeros(3)
    hogan_schaub_mtq_dump(
        np.array([0.3, -0.1, 0.1]),
        np.eye(3),
        2e-6,
        np.array([0.1, -0.2, 0.0]),
        np.array([0.0, 0.0, 2e-5]),
        _mag_config(),
        np.eye(3),
        np.ones(3),
        dipole,
    )
    np.testing.assert_allclose(dipole, [0.01, -0.02, 0.0], rtol=0.0, atol=1e-15)


def test_scalar_and_broadcast_vector_are_bitwise_equal() -> None:
    h = np.array([0.31, -0.17, 0.05, 0.123])
    s3 = 1.0 / np.sqrt(3.0)
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s3, s3, s3]])
    t = HoganSchaubManagement(gain=0.37, target_momentum=0.021).target_vector(4)
    np.testing.assert_array_equal(t, [0.021] * 4)

    # Reference: the scalar formula gain * (h_i - t) written out per wheel.
    u0 = hogan_schaub_u0(h, 0.37, t)
    assert all(u0[i] == 0.37 * (h[i] - 0.021) for i in range(4))
    assert np.array_equal(u0, hogan_schaub_u0(h, 0.37, 0.021))

    b = np.array([1.3e-5, -2.1e-5, 0.7e-5])
    dip = np.zeros(3)
    hogan_schaub_mtq_dump(h, axes, 1e-5, t, b, _mag_config(), np.eye(3), np.full(3, 10.0), dip)
    e = np.zeros(3)
    for w in range(4):
        e += axes[w] * (h[w] - 0.021)
    expected = (1e-5 / np.dot(b, b)) * np.cross(e, b)
    assert np.array_equal(dip, expected)
