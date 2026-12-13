import numpy as np
import pytest
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_ekf import (
    step as ekf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf import (
    step as mekf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_mekf import (
    step_augmented,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.direction_updates import (
    measurement,
    update,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)


def test_direction_corrections_reduce_error_and_preserve_covariance():
    q = np.array([1.0, 0, 0, 0])
    refs = np.array([[0.3, 0.2, 1.0], [0.4, 0.3, 1.0], [-0.3, 0.4, 1.0]])
    # Kind 8 is the coarse Sun sensor pair: the EKF and MEKF sensor loops
    # must route it to the direction update too.
    for kind in (1, 3, 4, 5, 8):
        width = 3 if kind == 1 else (1 if kind in (3, 8) else 2)
        config = (
            np.array([kind]),
            q[None, :],
            q[None, :],
            np.zeros((1, 6)),
            np.eye(6)[None, :, :] * 0.001,
            np.array([[0.0, 0, 1.0]]),
            np.ones((1, 2)),
            np.array([[100.0, 1.0, 0.001]]),
            np.ones(1, dtype=np.bool_),
            np.zeros(1, dtype=np.int64),
            np.zeros(9, dtype=np.int64),
            np.zeros(9, dtype=np.int64),
        )
        readings = measurement(q, 0, config, refs)
        initial = rotation_vector_to_quaternion(np.array([0.04, -0.03, 0.01]))
        for step, n in ((ekf, 7), (mekf, 6)):
            out, _, p = step(
                initial,
                np.zeros(3),
                np.eye(n) * 0.1,
                np.zeros((3, 3)),
                0.0,
                readings,
                config,
                references=refs,
            )
            assert np.linalg.norm(
                measurement(out, 0, config, refs) - readings
            ) < np.linalg.norm(measurement(initial, 0, config, refs) - readings)
            assert np.linalg.eigvalsh(p).min() > -1e-10


def test_coarse_sun_prediction_uses_sun_direction_not_metres():
    # The filters predict the CSS reading from the satellite-to-Sun vector in
    # metres. Expected k * cos(theta) by hand: k = 2, Sun direction (.6, 0, .8).
    # A 180 deg turn about (1, 1, 0) has matrix 2 a a^T - I in either
    # quaternion convention and takes the Sun to (0, .6, -.8) in body axes.
    au = 1.495978707e11  # IAU 2012 Resolution B2, metres
    refs = np.array([[0.0, 0.0, 1.0], [0.6 * au, 0.0, 0.8 * au], [0.0, 0.0, 1.0]])
    identity = np.array([1.0, 0, 0, 0])
    turned = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    for q, normal, expected in (
        (identity, (1.0, 0.0, 0.0), 1.2),
        (identity, (0.0, 0.0, 1.0), 1.6),
        (identity, (-1.0, 0.0, 0.0), 0.0),
        (turned, (0.0, 1.0, 0.0), 1.2),
        (turned, (0.0, 0.0, -1.0), 1.6),
    ):
        config = (
            np.array([3]),
            identity[None, :],
            identity[None, :],
            np.zeros((1, 6)),
            np.zeros((1, 6, 6)),
            np.array([normal]),
            np.ones((1, 2)),
            np.array([[10.0, 2.0, 0.001]]),
            np.ones(1, dtype=np.bool_),
            np.zeros(1, dtype=np.int64),
            np.zeros(8, dtype=np.int64),
            np.zeros(8, dtype=np.int64),
        )
        np.testing.assert_allclose(
            measurement(q, 0, config, refs), [expected], atol=1e-12
        )


def test_coarse_sun_sensor_pair_update_matches_the_scalar_kalman_update():
    # Code 8, a pair along x with gains 0.3 (+x lit) and 0.2 (-x lit); its
    # scalars row holds the negative gain, the positive gain and the noise std.
    # Worked by hand: h = k (s x a)^T = (0, 0.8 k, 0), S = h P h^T + sigma^2,
    # K = P h^T / S, and the update turns the estimate about y by K r.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    p_att, sigma = 1e-3, 1e-3
    for sign, gain in ((1.0, 0.3), (-1.0, 0.2)):
        refs = np.array([[0.0, 0.0, 1.0], [sign * 0.6e11, 0.0, 0.8e11], [0.0, 0.0, 1.0]])
        config = (
            np.array([8]),
            q[None, :],
            q[None, :],
            np.zeros((1, 6)),
            np.zeros((1, 6, 6)),
            np.array([[1.0, 0.0, 0.0]]),
            np.zeros((1, 2)),
            np.array([[0.2, 0.3, sigma]]),
            np.ones(1, dtype=np.bool_),
            np.zeros(1, dtype=np.int64),
            np.zeros(9, dtype=np.int64),
            np.zeros(9, dtype=np.int64),
        )
        predicted = gain * sign * 0.6
        assert measurement(q, 0, config, refs)[0] == pytest.approx(predicted, abs=1e-12)
        # 0.01 above the prediction; negative for the -x Sun, which a clipped
        # coarse Sun sensor could not report.
        p = np.diag([p_att] * 3 + [1e-6] * 3)
        q_new, _, p_new = update(q, np.zeros(3), p, np.array([predicted + 0.01]), config, refs, False)
        h = gain * 0.8
        s = h * h * p_att + sigma**2
        k = p_att * h / s
        angle = k * 0.01
        assert q_new[2] == pytest.approx(np.sin(angle / 2.0), rel=1e-6)
        assert abs(q_new[1]) < 1e-6 * angle and abs(q_new[3]) < 1e-6 * angle
        assert p_new[1, 1] == pytest.approx(p_att * sigma**2 / s, rel=1e-6)


@pytest.mark.parametrize("x,gain", [(-1e-9, 0.2), (0.0, 0.2), (1e-9, 0.3)])
def test_pair_ekf_gain_at_hemisphere_boundary(x, gain):
    # The Sun is within 1e-9 rad of perpendicular. A finite difference
    # of the piecewise reading at ±1e-7 would average the two gains.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    prior, variance = 1e-3, 1e-4
    refs = np.array([[0.0, 0.0, 1.0], [x, 1.0, 0.0], [0.0, 0.0, 1.0]])
    config = (
        np.array([8]), q[None, :], q[None, :], np.full((1, 6), 0.03),
        np.zeros((1, 6, 6)), np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 2)),
        np.array([[0.2, 0.3, np.sqrt(variance)]]), np.ones(1, dtype=np.bool_),
        np.zeros(1, dtype=np.int64), np.zeros(9, dtype=np.int64), np.zeros(9, dtype=np.int64),
    )
    reading = np.array([gain * x + 0.03])
    # Only z rotation changes this reading. Its derivative is -k for a
    # local rotation, -2k for the z component of a unit quaternion at q=1.
    for full, n, j, slope in ((False, 6, 2, gain), (True, 7, 3, 2 * gain)):
        _, _, p = update(q, np.zeros(3), prior * np.eye(n), reading, config, refs, full)
        expected = 1.0 / (1.0 / prior + slope**2 / variance)
        assert p[j, j] == pytest.approx(expected, rel=1e-10)

    # For the augmented MEKF the estimated bias has its own unit derivative.
    _, _, _, p = step_augmented(
        q, np.zeros(3), np.array([0.03]), prior * np.eye(7), np.zeros((3, 3)),
        np.zeros(1), np.array([1, 0, 1, 0, 1, 0, 1, 1]), np.array([[0, 1]]),
        np.eye(3), np.zeros(3), np.zeros(3), 0.0, reading, config, refs,
    )
    expected = 1.0 / (1.0 / prior + gain**2 / (variance + prior))
    assert p[2, 2] == pytest.approx(expected, rel=1e-10)
