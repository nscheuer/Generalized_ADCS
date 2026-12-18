"""Analytic measurement Jacobians of the attitude filters against numerical ones.

Issue #882, sites S3, S10 and S11: the filters used to difference their
measurement predictions with one central step of 1e-7. They now use
formulas, checked here on Python, C++ and Rust:

* the direction sensors (magnetometer, coarse Sun, fine Sun, fine Earth) of
  the MEKF and augmented MEKF, in the left attitude error
  ``q_true = Exp(e) * q``, and of the seven-state EKF, in the four raw
  quaternion components through the normalisation;
* the star-tracker residual ``Log(z (M q)*)`` of the EKF in the raw
  components.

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
from GenADCS.tests.conformance._numerical_jacobian import (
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
