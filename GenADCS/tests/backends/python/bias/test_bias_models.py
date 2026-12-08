"""Closed-form and statistical tests for the sensor bias model record."""

import numpy as np
import pytest

from GenADCS.backends.python.bias import (
    Bias,
    FixedBias,
    LinearDrift,
    RandomWalkBias,
    ScaleFactorError,
)
from GenADCS.backends.python.bias.bias import advance_bias, as_bias_model

STREAMS = 4000  # independent components per statistical test


def test_named_classes_fill_the_model_record() -> None:
    fixed = FixedBias(1e-3)
    assert fixed.bias[0] == 1e-3 and fixed.std_bias[0] == 0.0
    assert fixed.drift_rate[0] == 0.0 and fixed.scale_factor_error[0] == 0.0
    drift = LinearDrift(2e-6, 5e-4)
    assert drift.bias[0] == 5e-4 and drift.drift_rate[0] == 2e-6
    assert drift.std_bias[0] == 0.0 and drift.scale_factor_error[0] == 0.0
    walk = RandomWalkBias(3e-5, -1e-3)
    assert walk.bias[0] == -1e-3 and walk.std_bias[0] == 3e-5
    assert walk.drift_rate[0] == 0.0
    scale = ScaleFactorError(0.02)
    assert scale.scale_factor_error[0] == 0.02 and scale.bias[0] == 0.0
    for model in (fixed, drift, walk, scale):
        assert bool(model)
        assert isinstance(model.copy(), Bias)
    assert not Bias()
    assert not LinearDrift(0.0)


def test_default_signature_matches_v022() -> None:
    model = Bias([1.0, -2.0], [0.5, 2.0], (-1.0, 3.0))
    np.testing.assert_array_equal(model.bias, [1.0, -2.0])
    np.testing.assert_array_equal(model.std_bias, [0.5, 2.0])
    np.testing.assert_array_equal(model.bounds[0], [-1.0, -1.0])
    np.testing.assert_array_equal(model.drift_rate, [0.0, 0.0])
    np.testing.assert_array_equal(model.scale_factor_error, [0.0, 0.0])
    np.testing.assert_array_equal(model.process_psd(), np.diag([0.25, 4.0]))
    np.testing.assert_array_equal(model.process_covariance(4.0), np.diag([1.0, 16.0]))


@pytest.mark.parametrize("fraction", [-1.0, -1.5, np.nan, np.inf])
def test_scale_factor_gain_must_be_positive_and_finite_as_in_v022(
    fraction: float,
) -> None:
    # 0.2.2 rejected Sensor(scale_factor=g) unless g > 0 and finite; here g = 1 + f.
    with pytest.raises(ValueError, match="greater than -1"):
        Bias(0.0, scale_factor_error=[0.0, fraction])
    with pytest.raises(ValueError, match="greater than -1"):
        ScaleFactorError(fraction)
    assert ScaleFactorError(-0.999).scale_factor_error[0] == -0.999


@pytest.mark.parametrize("rate", [np.nan, np.inf, -np.inf])
def test_drift_rate_must_be_finite(rate: float) -> None:
    with pytest.raises(ValueError, match="drift_rate must be finite"):
        LinearDrift(rate)
    with pytest.raises(ValueError, match="drift_rate must be finite"):
        Bias([0.0, 0.0], drift_rate=[1e-6, rate])


def test_advance_bias_kernel_is_drift_plus_scaled_draw_then_clip() -> None:
    current = np.array([1.0, -2.0, 0.5])
    drift = np.array([0.25, 0.0, -1.0])
    sigma = np.array([0.5, 2.0, 0.0])
    lower = np.array([-10.0, -3.0, -10.0])
    upper = np.array([10.0, 10.0, 10.0])
    draw = np.array([1.0, -1.0, 7.0])
    result = advance_bias(current, drift, sigma, lower, upper, 4.0, draw)
    # 1 + 0.25*4 + 0.5*2*1 = 3; -2 + 2*2*(-1) = -6 -> clipped to -3; 0.5 - 4 = -3.5
    np.testing.assert_allclose(result, [3.0, -3.0, -3.5], rtol=0, atol=1e-15)


def test_linear_drift_after_k_steps_is_closed_form() -> None:
    model = LinearDrift(2e-6, 1e-3)
    steps, dt = 1000, 0.25
    for _ in range(steps):
        model.advance(dt)
    assert model.bias[0] == pytest.approx(1e-3 + 2e-6 * steps * dt, abs=1e-12)


def test_no_step_for_nonpositive_elapsed_time_and_first_update_records_time() -> None:
    model = Bias(1.0, 0.5, drift_rate=0.1)
    model.advance(0.0)
    model.advance(-1.0)
    assert model.bias[0] == 1.0
    model._update_bias(0.25)
    assert model.bias[0] == 1.0 and model.last_bias_time == 0.25
    model._update_bias(0.25)
    assert model.bias[0] == 1.0
    century = 36525.0 * 86400.0
    model.std_bias[:] = 0.0
    model._update_bias(0.25 + 10.0 / century)
    assert model.bias[0] == pytest.approx(1.0 + 0.1 * 10.0, abs=1e-6)


def _walk(sigma: float, dt: float, steps: int, seed: int) -> np.ndarray:
    model = Bias(np.zeros(STREAMS), sigma)
    history = np.empty((steps + 1, STREAMS))
    history[0] = model.bias
    for k in range(steps):
        model.advance(dt, seed=seed)
        history[k + 1] = model.bias
    return history


def test_random_walk_mean_and_variance_grow_as_sigma_squared_t() -> None:
    sigma, dt, steps = 3e-5, 2.0, 40
    history = _walk(sigma, dt, steps, seed=11)
    tolerance = 5.0 * np.sqrt(2.0 / (STREAMS - 1))
    for k in (steps // 2, steps):
        expected = sigma**2 * k * dt
        values = history[k]
        assert abs(values.mean()) < 5.0 * np.sqrt(expected / STREAMS)
        assert values.var(ddof=1) == pytest.approx(expected, rel=tolerance)


def test_random_walk_variance_does_not_depend_on_the_step() -> None:
    sigma, total = 3e-5, 80.0
    tolerance = 5.0 * np.sqrt(2.0 / (STREAMS - 1))
    for dt, seed in ((2.0, 21), (0.5, 22)):
        end = _walk(sigma, dt, int(total / dt), seed)[-1]
        assert end.var(ddof=1) == pytest.approx(sigma**2 * total, rel=tolerance)


def test_random_walk_increments_are_uncorrelated() -> None:
    history = _walk(1.0, 1.0, 2, seed=31)
    first, second = history[1] - history[0], history[2] - history[1]
    assert abs(np.corrcoef(first, second)[0, 1]) < 5.0 / np.sqrt(STREAMS)


def test_bounds_are_never_exceeded() -> None:
    model = Bias(np.zeros(STREAMS), 1.0, (-0.5, 0.75), drift_rate=0.05)
    for _ in range(50):
        model.advance(1.0, seed=41)
        assert model.bias.min() >= -0.5 and model.bias.max() <= 0.75
    assert model.bias.max() == 0.75 and model.bias.min() == -0.5


def test_broadcast_and_copy_carry_every_field() -> None:
    model = Bias(1.0, 2.0, (-3.0, 4.0), drift_rate=5.0, scale_factor_error=6.0)
    wide = model.broadcast_to(3, owner="Gyroscope")
    for values, expected in (
        (wide.bias, 1.0),
        (wide.std_bias, 2.0),
        (wide.bounds[0], -3.0),
        (wide.bounds[1], 4.0),
        (wide.drift_rate, 5.0),
        (wide.scale_factor_error, 6.0),
    ):
        np.testing.assert_array_equal(values, np.full(3, expected))
    wide.bias[0] = 9.0
    assert model.bias[0] == 1.0
    np.testing.assert_array_equal(
        LinearDrift(2.0, 1.0).broadcast_to(3).drift_rate, np.full(3, 2.0)
    )
    with pytest.raises(ValueError, match="Gyroscope bias model has 2 entries"):
        Bias([1.0, 2.0]).broadcast_to(3, owner="Gyroscope")


def test_apply_adds_bias_and_scale_factor_error() -> None:
    model = Bias([0.1, -0.2], scale_factor_error=[0.01, -0.02])
    np.testing.assert_allclose(
        model.apply(np.array([10.0, 20.0]), 1.0),
        [1.01 * 10.0 + 0.1, 0.98 * 20.0 - 0.2],
        rtol=1e-15,
    )


def test_as_bias_model_keeps_a_constant_vector_and_copies_a_model() -> None:
    vector = np.array([1.0, 2.0, 3.0])
    model, current = as_bias_model(vector, 3)
    assert current is vector
    np.testing.assert_array_equal(model.bias, vector)
    assert not np.any(model.std_bias) and not np.any(model.drift_rate)
    source = RandomWalkBias(0.5, 0.25)
    model, current = as_bias_model(source, 3, "Magnetometer")
    assert model is not source
    np.testing.assert_array_equal(current, np.full(3, 0.25))
    np.testing.assert_array_equal(model.std_bias, np.full(3, 0.5))
