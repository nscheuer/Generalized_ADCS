"""Analytic measurement Jacobians of the attitude filters against numerical ones.

Issue #882, sites S3, S10 and S11: the filters used to difference their
measurement predictions with one central step of 1e-7. They now use
formulas, checked here on Python, C++ and Rust:

* the direction sensors (magnetometer, coarse Sun, fine Sun, fine Earth) of
  the MEKF and augmented MEKF, in the left attitude error
  ``q_true = Exp(e) * q``, and of the seven-state EKF, in the four raw
  quaternion components through the normalisation;
* the star-tracker residual ``Log(z (M q)*)`` of the EKF in the raw
  components, and of the MEKF and augmented MEKF in the left error;
* the augmented MEKF bias columns, the clipped prediction in the bias.

The MEKF and EKF linearise the coarse Sun sensor before its cosine cut-off
and clip (``clipped=False``); the augmented MEKF linearises the clipped
reading, with its own bias estimate in place of the configured bias. Both are
checked.

The reference is ``_numerical_jacobian``: Richardson-extrapolated central
differences (numdifftools) of each backend's own prediction. On these
smooth functions it has 12 to 13 correct digits: the largest difference from
the formulas over these cases is 3e-12 of the largest entry. The tolerance,
1e-10 of the largest entry, is 30 times that and 10 to 100 times below the
error of the old single 1e-7 step on the same cases (1e-9 to 1e-8, mostly
rounding: about 1e-16 / 1e-7 of the reading over its slope), so it would
not pass the old differences.
Random attitudes keep away from the switching surfaces (field of view,
cosine cut-off, clip and saturation), where the derivative jumps; rows held
at a limit are checked separately.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    left_attitude_jacobian,
    quaternion_exp,
    quaternion_jacobian,
    quaternion_multiply,
    random_quaternion,
    relative_error,
)

BACKENDS = ("python", "cpp", "rust")
KINDS = {"magnetometer": 0, "coarse_sun": 1, "fine_sun": 2, "fine_earth": 3}
CASES = 25
# Size of a bias estimate, small against the reading (tesla for the magnetometer).
BIAS_SCALE = {"magnetometer": 1e-6, "coarse_sun": 0.05, "fine_sun": 0.01, "fine_earth": 0.01}
TOLERANCE = 1e-10
# Rounding differences only: the backends evaluate the same formula.
BACKEND_TOLERANCE = 1e-12
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
_ESTIMATOR = "GenADCS.backends.{}.hardware.ADCS_subsystem.estimator.attitude_estimator"


def _python(name: str) -> Any:
    return import_module(f"{_ESTIMATOR.format('python')}.{name}")


def _native(backend: str) -> Any:
    base = _ESTIMATOR.format(backend)
    return import_module(f"{base}._attitude_estimator" if backend == "cpp" else base)


def _scene(seed: int) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Four direction sensors with random mountings and biases, and their references.

    Saturation limits are far above the readings, so nothing is clipped.
    """
    rng = np.random.default_rng(seed)

    def mount() -> np.ndarray:
        return random_quaternion(rng)

    sensors = [
        Magnetometer(
            np.zeros(3), mount(), mount(), 1e-3, np.eye(3) * 1e-14, rng.normal(size=3) * 1e-6
        ),
        CoarseSunSensor(
            np.zeros(3),
            mount(),
            mount(),
            rng.normal(size=3),
            rng.uniform(0.5, 2.0),
            10.0,
            1e-4,
            rng.uniform(0.0, 0.1),
            np.deg2rad(90.0),
        ),
        FineSunSensor(
            np.zeros(3),
            mount(),
            mount(),
            np.eye(2) * 1e-6,
            rng.normal(size=2) * 0.01,
            np.deg2rad([80.0, 80.0]),
        ),
        FineEarthSensor(
            np.zeros(3),
            mount(),
            mount(),
            np.eye(2) * 1e-6,
            rng.normal(size=2) * 0.01,
            np.deg2rad([80.0, 80.0]),
        ),
    ]
    environment = Environment(
        ephemeris=cast(EphemerisModel, object()), magnetic_field=cast(Any, object())
    )
    config = tuple(prepare_sensors(cast(list[Sensor], sensors), environment))
    # Field in tesla, Sun and Earth directions in metres: only the
    # magnetometer reads the size of its reference.
    references = np.array(
        [rng.normal(size=3) * 3e-5, rng.normal(size=3) * 1.5e11, rng.normal(size=3) * 7e6]
    )
    return config, references


class _Predictor:
    """One backend's direction prediction and analytic Jacobian for one scene."""

    def __init__(self, backend: str, config: tuple[np.ndarray, ...], references: np.ndarray):
        self.backend = backend
        self.config = config
        self.references = references
        self.sensors: list[Any] = []
        if backend == "cpp":
            native = _native("cpp")
            for i in range(config[0].size):
                item = native.Sensor()
                code = int(config[0][i])
                item.code = code
                item.orientation = config[1][i]
                item.misalignment = config[2][i]
                item.bias = config[3][i][:3]
                item.noise_cholesky = config[4][i][:3, :3]
                item.reference = references[0 if code == 1 else (2 if code == 5 else 1)]
                item.normal = config[5][i]
                item.fov = config[6][i]
                item.saturation = float(config[7][i][0])
                item.sensitivity = float(config[7][i][1])
                item.noise_std = float(config[7][i][2])
                self.sensors.append(item)

    def with_bias(self, index: int, bias: np.ndarray) -> _Predictor:
        """The same scene with sensor ``index`` reading with ``bias`` (an estimate)."""
        table = self.config[3].copy()
        table[index, : bias.size] = bias
        config = self.config[:3] + (table,) + self.config[4:]
        return _Predictor(self.backend, config, self.references)

    def predict(self, q: np.ndarray, index: int, clipped: bool) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if self.backend == "python":
            updates = _python("direction_updates")
            if clipped:
                return updates.measurement(q, index, self.config, self.references)
            return updates.latent_measurement(q, index, self.config, self.references)
        if self.backend == "cpp":
            return np.asarray(_native("cpp").direction_prediction(self.sensors[index], q, clipped))
        return np.asarray(
            _native("rust").direction_prediction(self.config, self.references, index, q, clipped)
        )

    def jacobian(self, q: np.ndarray, index: int, clipped: bool, full: bool) -> np.ndarray:
        expected = self.predict(q, index, clipped)
        if self.backend == "python":
            updates = _python("direction_updates")
            h = updates.attitude_jacobian(q, index, self.config, self.references, expected, clipped)
            return h @ updates.quaternion_error_jacobian(q) if full else h
        if self.backend == "cpp":
            return np.asarray(
                _native("cpp").direction_attitude_jacobian(
                    self.sensors[index], q, expected, clipped, full
                )
            )
        return np.asarray(
            _native("rust").direction_attitude_jacobian(
                self.config, self.references, index, q, expected, clipped, full
            )
        )

    def bias_jacobian(self, q: np.ndarray, index: int) -> np.ndarray:
        """Derivative of the clipped prediction in the bias, as the full square matrix."""
        expected = self.predict(q, index, True)
        diagonal: Any
        if self.backend == "python":
            diagonal = _python("direction_updates").bias_jacobian(index, self.config, expected)
        elif self.backend == "cpp":
            diagonal = _native("cpp").direction_bias_jacobian(self.sensors[index], expected)
        else:
            diagonal = _native("rust").direction_bias_jacobian(
                self.config, self.references, index, expected
            )
        columns: np.ndarray = np.asarray(diagonal, dtype=float)
        return np.diag(columns)

    def with_saturation(self, index: int, saturation: float) -> _Predictor:
        """The same scene with sensor ``index`` clamped at ``saturation``."""
        scalars = self.config[7].copy()
        scalars[index, 0] = saturation
        config = self.config[:7] + (scalars,) + self.config[8:]
        return _Predictor(self.backend, config, self.references)


def _readable_attitude(
    predictor: _Predictor, index: int, clipped: bool, rng: np.random.Generator
) -> np.ndarray:
    """Random attitude at least 0.1 rad from every switching surface of sensor ``index``."""
    updates = _python("direction_updates")
    config, references = predictor.config, predictor.references
    for _ in range(10_000):
        q = random_quaternion(rng)
        kind = config[0][index]
        if kind in (4, 5):
            if updates.outside_fov_angle(q, index, config, references) < -0.1:
                return q
            continue
        if kind == 3:
            # 0.1 rad from the cut-off; the clip limits are far away.
            cosine = (
                updates.coarse_sun_latent(q, index, config, references) - config[3][index, 0]
            ) / config[7][index, 1]
            if not clipped or cosine > np.sin(0.1):
                return q
            continue
        return q
    raise AssertionError("no attitude away from the switching surfaces")


def _numerical(
    predictor: _Predictor, q: np.ndarray, index: int, clipped: bool, full: bool
) -> np.ndarray:
    def reading(x: np.ndarray) -> np.ndarray:
        return predictor.predict(x, index, clipped)

    if full:
        return quaternion_jacobian(reading, q)
    return left_attitude_jacobian(reading, q)


@pytest.mark.parametrize("full", [False, True], ids=["left_error", "raw_quaternion"])
@pytest.mark.parametrize("clipped", [False, True], ids=["latent", "clipped"])
@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_direction_jacobian_matches_high_precision_differences(
    backend: str, kind: str, clipped: bool, full: bool
) -> None:
    """25 random scenes and attitudes per case, against the backend's own prediction."""
    index = KINDS[kind]
    rng = np.random.default_rng(1000 + index)
    worst = 0.0
    for case in range(CASES):
        predictor = _Predictor(backend, *_scene(case))
        q = _readable_attitude(predictor, index, clipped, rng)
        if clipped and case % 2:
            # The augmented MEKF predicts with its own bias estimate.
            predictor = predictor.with_bias(index, rng.normal(size=3) * BIAS_SCALE[kind])
        analytic = predictor.jacobian(q, index, clipped, full)
        numerical = _numerical(predictor, q, index, clipped, full)
        assert analytic.shape == numerical.shape
        worst = max(worst, relative_error(analytic, numerical))
    assert worst < TOLERANCE, f"largest relative error {worst:.3e}"


@pytest.mark.parametrize("full", [False, True], ids=["left_error", "raw_quaternion"])
@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_direction_jacobian_agrees_with_python(backend: str, kind: str, full: bool) -> None:
    index = KINDS[kind]
    rng = np.random.default_rng(2000 + index)
    for case in range(CASES):
        config, references = _scene(case)
        reference = _Predictor("python", config, references)
        native = _Predictor(backend, config, references)
        q = _readable_attitude(reference, index, False, rng)
        expected = reference.jacobian(q, index, False, full)
        actual = native.jacobian(q, index, False, full)
        assert relative_error(actual, expected) < BACKEND_TOLERANCE


@pytest.mark.parametrize("backend", BACKENDS)
def test_rows_held_at_a_limit_are_zero(backend: str) -> None:
    """A saturated magnetometer axis and a clipped coarse Sun reading do not move.

    The numerical derivative agrees away from the limit, so this is the
    same check with the limit inside the scene.
    """
    config, references = _scene(7)
    rng = np.random.default_rng(7)
    # Saturate the magnetometer axis with the largest reading, the others
    # well inside the limit.
    q = random_quaternion(rng)
    field = np.abs(_Predictor("python", config, references).predict(q, 0, True))
    while not np.sort(field)[1] < 0.5 * np.max(field):
        q = random_quaternion(rng)
        field = np.abs(_Predictor("python", config, references).predict(q, 0, True))
    axis = int(np.argmax(field))
    scalars = config[7].copy()
    scalars[0, 0] = 0.5 * (field[axis] + np.sort(field)[1])
    saturated = config[:7] + (scalars,) + config[8:]
    predictor = _Predictor(backend, saturated, references)
    analytic = predictor.jacobian(q, 0, True, False)
    assert np.all(analytic[axis] == 0.0)
    assert np.all(np.any(analytic[np.arange(3) != axis] != 0.0, axis=1))
    numerical = _numerical(predictor, q, 0, True, False)
    assert relative_error(analytic, numerical) < TOLERANCE

    # Coarse Sun sensor: Sun behind it (cosine below -0.1), clipped reading zero.
    def cosine(q: np.ndarray) -> float:
        latent = _Predictor("python", config, references).predict(q, 1, False)[0]
        return float((latent - config[3][1, 0]) / config[7][1, 1])

    q = random_quaternion(rng)
    while not cosine(q) < -0.1:
        q = random_quaternion(rng)
    predictor = _Predictor(backend, config, references)
    assert np.all(predictor.jacobian(q, 1, True, False) == 0.0)
    assert np.all(predictor.jacobian(q, 1, True, True) == 0.0)
    assert np.any(predictor.jacobian(q, 1, False, False) != 0.0)


WIDTH = {"magnetometer": 3, "coarse_sun": 1, "fine_sun": 2, "fine_earth": 2}


def _unclamped(predictor: _Predictor, q: np.ndarray, index: int, bias: np.ndarray) -> np.ndarray:
    """The reading before the clamp: the prediction with the limit far away."""
    loose = predictor.with_saturation(index, 1e300).with_bias(index, bias)
    if predictor.config[0][index] == 1:
        return loose.predict(q, index, True)
    # Coarse Sun: sensitivity * max(cosine, 0) + bias, which may be negative.
    cosine = (loose.predict(q, index, False)[0] - bias[0]) / predictor.config[7][index, 1]
    return np.array([predictor.config[7][index, 1] * max(cosine, 0.0) + bias[0]])


def _bias_case(
    predictor: _Predictor, kind: str, index: int, rng: np.random.Generator
) -> tuple[_Predictor, np.ndarray, np.ndarray]:
    """Random attitude, bias and limit with every reading 5 % of the limit off it.

    About half the magnetometer and coarse Sun cases hold a reading at a
    limit: a saturated magnetometer axis, a coarse Sun reading at its
    saturation, or at zero (behind the sensor or with a negative bias).
    """
    for _ in range(10_000):
        q = _readable_attitude(predictor, index, False, rng)
        if kind == "magnetometer":
            bias = rng.normal(size=3) * BIAS_SCALE[kind]
            unclamped = np.abs(_unclamped(predictor, q, index, bias))
            saturation = rng.uniform(0.3, 1.5) * np.max(unclamped)
            margin = 0.05 * saturation
        elif kind == "coarse_sun":
            bias = np.array([rng.uniform(-1.0, 1.0), 0.0, 0.0])
            unclamped = _unclamped(predictor, q, index, bias)
            saturation = rng.uniform(0.5, 2.5)
            margin = 0.02
            if not abs(unclamped[0]) > margin:
                continue
        else:
            bias = rng.normal(size=2) * BIAS_SCALE[kind]
            return predictor.with_bias(index, bias), q, bias
        if np.all(np.abs(unclamped - saturation) > margin):
            case = predictor.with_saturation(index, saturation).with_bias(index, bias)
            return case, q, bias[: WIDTH[kind]]
    raise AssertionError("no reading away from the limits")


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_bias_jacobian_matches_high_precision_differences(backend: str, kind: str) -> None:
    """The augmented MEKF bias columns: d (clipped prediction) / d bias.

    One inside the limits, zero where the clamp holds the reading. The
    numerical derivative is of the backend's own clipped prediction in the
    bias estimate, with the bias scaled so that the differencing steps stay
    far inside the 2 % margin from the limits.
    """
    index = KINDS[kind]
    rng = np.random.default_rng(5000 + index)
    # The steps reach a few 1e-3 of this: far inside the margin from the limits.
    scale = {"magnetometer": 1e-5, "coarse_sun": 0.5}.get(kind, 1.0)
    held = inside = 0
    held_behind = 0
    for case in range(2 * CASES):
        predictor, q, bias = _bias_case(_Predictor(backend, *_scene(case)), kind, index, rng)
        analytic = predictor.bias_jacobian(q, index)

        def reading(
            x: np.ndarray, p: _Predictor = predictor, b: np.ndarray = bias, q: np.ndarray = q
        ) -> np.ndarray:
            return p.with_bias(index, b + scale * x).predict(q, index, True)

        numerical = jacobian(reading, np.zeros(bias.size)) / scale
        assert analytic.shape == numerical.shape == (WIDTH[kind], WIDTH[kind])
        assert np.max(np.abs(analytic - numerical)) < TOLERANCE
        diagonal: np.ndarray = np.diag(analytic)
        held += np.count_nonzero(diagonal == 0.0)
        inside += np.count_nonzero(diagonal == 1.0)
        if kind == "coarse_sun":
            latent = predictor.predict(q, index, False)[0] - bias[0]
            held_behind += int(latent < 0.0 and diagonal[0] == 1.0)
    assert inside > 0
    if kind in ("magnetometer", "coarse_sun"):
        assert held > 0
    if kind == "coarse_sun":
        # Behind the sensor a positive bias still reads, one for one.
        assert held_behind > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_bias_columns_at_the_limit(backend: str) -> None:
    """At the limit the clamp has one-sided derivatives; the filter takes zero.

    A reading exactly at the limit counts as held, for the bias column as for
    the attitude rows: the filter treats a reading at its limit as saturated
    and does not move the bias on that axis. Just inside, both are back.
    """
    config, references = _scene(11)
    rng = np.random.default_rng(11)
    base = _Predictor(backend, config, references)
    q = random_quaternion(rng)
    bias = np.array([2e-7, -3e-7, 1e-7])
    field = np.abs(_unclamped(base, q, 0, bias))
    axis = int(np.argmax(field))
    for factor, held in ((1.0, True), (1.0 + 1e-9, False)):
        predictor = base.with_saturation(0, field[axis] * factor).with_bias(0, bias)
        columns = np.diag(predictor.bias_jacobian(q, 0))
        rows = predictor.jacobian(q, 0, True, False)
        assert bool(columns[axis] == 0.0) is held
        assert bool(np.all(rows[axis] == 0.0)) is held
        assert np.all(np.delete(columns, axis) == 1.0)
    # One-sided: towards the inside the reading follows the bias, outwards it stays.
    predictor = base.with_saturation(0, field[axis])
    sign = np.sign(_unclamped(base, q, 0, bias)[axis])
    step = np.zeros(3)
    step[axis] = 1e-9
    at = predictor.with_bias(0, bias).predict(q, 0, True)[axis]
    inwards = predictor.with_bias(0, bias - sign * step).predict(q, 0, True)[axis]
    outwards = predictor.with_bias(0, bias + sign * step).predict(q, 0, True)[axis]
    assert outwards == at
    assert abs(abs(inwards - at) - 1e-9) < 1e-15

    # Coarse Sun sensor: a reading of exactly zero or exactly the saturation is held.
    sun = _Predictor(backend, config, references)
    no_bias = np.zeros(1)

    def cosine(q: np.ndarray) -> float:
        latent = sun.with_bias(1, no_bias).predict(q, 1, False)[0]
        return float(latent / config[7][1, 1])

    q = random_quaternion(rng)
    while not cosine(q) < -0.1:
        q = random_quaternion(rng)
    behind = sun.with_bias(1, no_bias)
    assert behind.predict(q, 1, True)[0] == 0.0
    assert np.all(behind.bias_jacobian(q, 1) == 0.0)
    assert np.all(behind.with_bias(1, np.array([1e-9])).bias_jacobian(q, 1) == 1.0)
    while not cosine(q) > 0.1:
        q = random_quaternion(rng)
    reading = sun.with_saturation(1, 1e300).with_bias(1, no_bias).predict(q, 1, True)[0]
    for factor, held in ((1.0, True), (1.0 + 1e-9, False)):
        predictor = sun.with_saturation(1, reading * factor).with_bias(1, no_bias)
        assert bool(predictor.bias_jacobian(q, 1)[0, 0] == 0.0) is held
        assert bool(np.all(predictor.jacobian(q, 1, True, False) == 0.0)) is held


@pytest.mark.parametrize("backend", BACKENDS)
def test_augmented_mekf_keeps_the_bias_of_a_saturated_axis(backend: str) -> None:
    """One augmented MEKF step with the third axis of the prediction saturated.

    The reading on that axis is just inside the limit, so the residual is not
    zero. With no prior correlation between the bias and the other states,
    the zero bias column leaves that bias, and its variance, where they
    were; the two readable axes move theirs. (Before, the column was one: the
    filter moved the saturated axis's bias by almost the whole residual and
    shrank its variance a hundredfold.)
    """
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    field = np.array([2.5e-5, -1.0e-5, 3.5e-5])
    saturation = 3.0e-5
    chol = np.eye(3) * 1e-7
    magnetometer = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, saturation, chol @ chol.T, np.zeros(3), True
    )
    if backend == "cpp":
        sensor = _native("cpp").Sensor()
        sensor.code = 1
        sensor.orientation = IDENTITY
        sensor.misalignment = IDENTITY
        sensor.noise_cholesky = chol
        sensor.saturation = saturation
        sensor.reference = field
        sensor.offset = 0
        sensor.estimate_bias = True
        sensors: list[Any] = [sensor]
        observation: tuple[Any, ...] = (sensors, field)
    else:
        sensors = [magnetometer]
        environment = Environment(
            ephemeris=cast(EphemerisModel, object()), magnetic_field=cast(Any, object())
        )
        config = tuple(prepare_sensors(cast(list[Sensor], sensors), environment))
        observation = (config, np.array([field, np.zeros(3), np.zeros(3)]))
    prior = np.array([1e-7, -2e-7, 3e-7])
    estimator = api.AugmentedAttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        np.diag(np.concatenate([np.full(6, 1e-4), np.full(3, 1e-12)])),
        np.eye(3) * 1e-10,
        sensor_bias_psd=1e-16,
        initial_sensor_bias=prior,
    )
    aug, psd, meta, bias_map, inertia = estimator.build_augmented_config(sensors)
    q, w, p, acceleration = estimator.prepare()
    np.testing.assert_array_equal(aug, prior)
    module = import_module(_ESTIMATOR.format(backend))
    readings = np.array([2.4e-5, -1.1e-5, 0.97 * saturation])
    _, _, after, covariance = module.step_augmented(
        q,
        w,
        aug,
        p,
        acceleration,
        psd,
        meta,
        bias_map,
        inertia,
        np.zeros(3),
        np.zeros(3),
        0.1,
        readings,
        *observation,
    )
    assert after[2] == prior[2]
    assert covariance[8, 8] >= p[8, 8]
    assert np.all(np.abs(after[:2] - prior[:2]) > 1e-9)
    assert np.all(np.diag(covariance)[6:8] < 0.5 * np.diag(p)[6:8])


def _tracker(backend: str) -> tuple[Any, Any]:
    if backend == "python":
        module = _python("attitude_ekf")
        return module._tracker_residual, module.tracker_jacobian
    native = _native(backend)
    return native.ekf_tracker_residual, native.ekf_tracker_jacobian


@pytest.mark.parametrize("backend", BACKENDS)
def test_tracker_jacobian_matches_high_precision_differences(backend: str) -> None:
    """60 random attitudes, mountings and readings; residuals up to 3 rad.

    ``H = -d residual / d q`` in the raw components. Readings are taken in
    either hemisphere: the residual does not depend on the sign.
    """
    residual_of, jacobian_of = _tracker(backend)
    rng = np.random.default_rng(3)
    worst = 0.0
    largest = 0.0
    for case in range(60):
        q = random_quaternion(rng)
        # Off-unit length: the Jacobian includes the normalisation.
        q *= rng.uniform(0.5, 2.0)
        mount = random_quaternion(rng)
        error = rng.normal(size=3)
        error *= rng.uniform(0.0, 3.0) / np.linalg.norm(error)
        if case < 5:
            error *= 1e-6 ** (case / 4.0)
        reading = quaternion_multiply(quaternion_exp(error), quaternion_multiply(mount, q))
        reading *= -1.0 if case % 2 else 1.0
        residual = np.asarray(residual_of(q, reading, mount))
        largest = max(largest, float(np.linalg.norm(residual)))
        analytic = np.asarray(jacobian_of(q, residual, mount))
        numerical = -quaternion_jacobian(
            lambda x, z=reading, m=mount: np.asarray(residual_of(x, z, m)), q
        )
        worst = max(worst, relative_error(analytic, numerical))
    assert largest > 2.5
    assert worst < TOLERANCE, f"largest relative error {worst:.3e}"


@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_tracker_jacobian_agrees_with_python(backend: str) -> None:
    py_residual, py_jacobian = _tracker("python")
    residual_of, jacobian_of = _tracker(backend)
    rng = np.random.default_rng(4)
    for _ in range(60):
        q = random_quaternion(rng)
        mount = random_quaternion(rng)
        reading = quaternion_multiply(
            quaternion_exp(rng.normal(size=3)), quaternion_multiply(mount, q)
        )
        residual = py_residual(q, reading, mount)
        np.testing.assert_allclose(residual_of(q, reading, mount), residual, rtol=0, atol=1e-14)
        expected = py_jacobian(q, residual, mount)
        assert relative_error(jacobian_of(q, residual, mount), expected) < BACKEND_TOLERANCE


def _mekf_tracker(backend: str) -> tuple[Any, Any]:
    if backend == "python":
        module = _python("attitude_mekf")
        return module.tracker_residual, module.tracker_jacobian
    native = _native(backend)
    return native.mekf_tracker_residual, native.mekf_tracker_jacobian


@pytest.mark.parametrize("backend", BACKENDS)
def test_mekf_tracker_jacobian_matches_high_precision_differences(backend: str) -> None:
    """MEKF and augmented MEKF: ``H = -d residual / d e``, residuals up to 3 rad.

    ``H = J_l(-r)^-1 R(M)``. The small-angle ``H = R(M)`` used before is
    exact only at ``r = 0``: off by about ``|r| / 2`` of its size, checked
    here so that the test cannot pass with it.
    """
    residual_of, jacobian_of = _mekf_tracker(backend)
    rng = np.random.default_rng(6)
    worst = 0.0
    largest = 0.0
    for case in range(60):
        q = random_quaternion(rng)
        mount = random_quaternion(rng)
        error = rng.normal(size=3)
        error *= rng.uniform(0.0, 3.0) / np.linalg.norm(error)
        if case < 5:
            error *= 1e-6 ** (case / 4.0)
        reading = quaternion_multiply(quaternion_exp(error), quaternion_multiply(mount, q))
        reading *= -1.0 if case % 2 else 1.0
        residual = np.asarray(residual_of(q, reading, mount))
        size = float(np.linalg.norm(residual))
        largest = max(largest, size)
        analytic = np.asarray(jacobian_of(residual, mount))
        numerical = -left_attitude_jacobian(
            lambda x, z=reading, m=mount: np.asarray(residual_of(x, z, m)), q
        )
        worst = max(worst, relative_error(analytic, numerical))
        if size > 1.0:
            assert relative_error(quaternion_to_dcm(mount), numerical) > 0.05 * size
    assert largest > 2.5
    assert worst < TOLERANCE, f"largest relative error {worst:.3e}"


@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_mekf_tracker_jacobian_agrees_with_python(backend: str) -> None:
    py_residual, py_jacobian = _mekf_tracker("python")
    residual_of, jacobian_of = _mekf_tracker(backend)
    rng = np.random.default_rng(8)
    for _ in range(60):
        q = random_quaternion(rng)
        mount = random_quaternion(rng)
        reading = quaternion_multiply(
            quaternion_exp(rng.normal(size=3)), quaternion_multiply(mount, q)
        )
        residual = py_residual(q, reading, mount)
        np.testing.assert_allclose(residual_of(q, reading, mount), residual, rtol=0, atol=1e-14)
        expected = py_jacobian(residual, mount)
        assert relative_error(jacobian_of(residual, mount), expected) < BACKEND_TOLERANCE
