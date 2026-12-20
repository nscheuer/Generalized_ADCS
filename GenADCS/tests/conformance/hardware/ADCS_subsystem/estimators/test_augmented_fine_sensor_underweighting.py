"""``fine_sensor_underweighting`` in the augmented UKF and SRUKF on every backend.

The augmented filters add the second-order term of the sequential UKF and
SRUKF (see ``test_fine_sensor_underweighting_reference.py``), built from the
attitude rows of their sigma points. The scenarios, the independent numpy
reference filter and the judging rules come from that file.

Measured on Python, C++ and Rust (identical values), gyro + fine Sun + fine
Earth sensor, 1 rad prior, targets 35 to 58 deg off boresight:

* seed 58, which starts 160 deg off: with the switch on (the default) the
  attitude error is below 1 deg after 4 ticks, 0.085 deg with a NEES of 10.6
  at tick 30. With the switch off it needs 69 ticks and is 7.2 deg off with a
  NEES of about 95,000 at tick 30;
* the 20 seeds: with the switch on every run is below 1 deg by tick 29 and
  three are above the 99% NEES bound at tick 30. With it off one run is still
  above 1 deg after 300 ticks and four are above the bound.
"""

from __future__ import annotations

import copyreg
import pickle
from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

from . import test_fine_sensor_underweighting_reference as reference

# The reference helpers are untyped numpy code shared with that file.
REF: Any = reference

BACKENDS = ("python", "cpp", "rust")
FILTERS = ("ukf", "srukf")
FOV = np.array([reference.FOV, reference.FOV])


def _step(backend: str, kind: str, underweighting: bool | None, kappa: float | None = None) -> Any:
    """``f(q, w, P, reading_row, sun, nadir) -> (q, w, P)`` with no augmented block.

    ``underweighting`` is passed as ``fine_sensor_underweighting``; ``None``
    passes nothing, so the step uses its default. ``kappa`` None keeps the
    augmented default ``3 - n``.
    """
    options: dict[str, Any] = {}
    if underweighting is not None:
        options["fine_sensor_underweighting"] = underweighting
    if kappa is not None:
        options["kappa"] = kappa
    sensors = [
        Gyroscope(
            np.zeros(3),
            reference.IDENTITY,
            reference.IDENTITY,
            10.0,
            np.eye(3) * reference.STD["gyro"] ** 2,
            np.zeros(3),
        ),
        FineSunSensor(
            np.zeros(3),
            reference.IDENTITY,
            reference.IDENTITY,
            np.eye(2) * reference.STD["fss"] ** 2,
            np.zeros(2),
            FOV,
        ),
        FineEarthSensor(
            np.zeros(3),
            reference.FES_MOUNT,
            reference.IDENTITY,
            np.eye(2) * reference.STD["fes"] ** 2,
            np.zeros(2),
            FOV,
        ),
    ]
    config = prepare_sensors(
        cast(list[Sensor], sensors), Environment(ephemeris=cast(EphemerisModel, object()))
    )
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    module = import_module(base)
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    cls = api.AugmentedAttitudeUKF if kind == "ukf" else api.AugmentedAttitudeSRUKF
    kernel = module.step_augmented_ukf if kind == "ukf" else module.step_augmented_srukf
    builder = cls(reference.IDENTITY, np.zeros(3), np.eye(6), 1e-10)
    zero = np.zeros(3)

    if backend == "cpp":
        native = import_module(f"{base}._attitude_estimator")
        native_sensors: list[Any] = []
        for i, sensor in enumerate(sensors):
            item = native.Sensor()
            item.code = int(config[0][i])
            item.offset = int(config[9][i])
            item.orientation = np.asarray(sensor.orientation, float)
            chol = np.zeros((3, 3))
            width = 3 if item.code == 0 else 2
            chol[:width, :width] = np.asarray(sensor.noise_cholesky)
            item.noise_cholesky = chol
            if item.code != 0:
                item.fov = FOV
            native_sensors.append(item)
        aug, aug_psd, meta, bias_map, inertia = builder.build_augmented_config(
            sensors=native_sensors
        )

        def native_run(
            q: np.ndarray,
            w: np.ndarray,
            p: np.ndarray,
            row: np.ndarray,
            sun: np.ndarray,
            nadir: np.ndarray,
        ) -> Any:
            native_sensors[1].reference = sun
            native_sensors[2].reference = nadir
            q1, w1, _, p1 = kernel(
                q,
                w,
                aug,
                p,
                reference.PSD,
                aug_psd,
                meta,
                bias_map,
                inertia,
                zero,
                zero,
                reference.DT,
                row,
                native_sensors,
                **options,
            )
            return q1, w1, p1

        return native_run

    aug, aug_psd, meta, bias_map, inertia = builder.build_augmented_config(sensors=sensors)

    def run(
        q: np.ndarray,
        w: np.ndarray,
        p: np.ndarray,
        row: np.ndarray,
        sun: np.ndarray,
        nadir: np.ndarray,
    ) -> Any:
        refs = np.array([np.zeros(3), sun, nadir])
        q1, w1, _, p1 = kernel(
            q,
            w,
            aug,
            p,
            reference.PSD,
            aug_psd,
            meta,
            bias_map,
            inertia,
            zero,
            zero,
            reference.DT,
            row,
            config,
            references=refs,
            **options,
        )
        return q1, w1, p1

    return run


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_option_is_on_by_default(backend: str, kind: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    cls = api.AugmentedAttitudeUKF if kind == "ukf" else api.AugmentedAttitudeSRUKF
    args = (reference.IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    assert cls(*args).fine_sensor_underweighting is True
    assert cls(*args, fine_sensor_underweighting=False).fine_sensor_underweighting is False


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", ("python", "cpp"))
def test_pickles_keep_the_option_and_old_pickles_load_with_it_off(backend: str, kind: str) -> None:
    """A pickle from before the option existed keeps its old (plain) update.

    Rust estimators do not pickle. An old Python pickle has no attribute; an
    old C++ pickle has one restore argument less.
    """
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    cls = api.AugmentedAttitudeUKF if kind == "ukf" else api.AugmentedAttitudeSRUKF
    args = (reference.IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    for value in (True, False):
        estimator = cls(*args, fine_sensor_underweighting=value)
        assert pickle.loads(pickle.dumps(estimator)).fine_sensor_underweighting is value
    estimator = cls(*args)
    old: Any
    if backend == "python":
        del estimator.__dict__["fine_sensor_underweighting"]
        old = pickle.loads(pickle.dumps(estimator))
    else:
        reduced: Any = copyreg.dispatch_table[cls](estimator)
        old = reduced[0](*reduced[1][:-1])
    assert old.fine_sensor_underweighting is False


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_underweighted_update_matches_numpy_reference(backend: str, kind: str) -> None:
    """One tick, fine Sun + fine Earth sensor, prior sigma 0.5 rad, kappa 0.

    With ``kappa = 0`` and no augmented block the augmented sigma points are
    those of the sequential reference filter, so its update applies unchanged.
    """
    run = _step(backend, kind, True, kappa=0.0)
    plain = _step(backend, kind, False, kappa=0.0)
    for seed in range(4):
        q, w, p, _, _, readings, sun, nadir = REF._scenario(seed, 0.5, 1)
        row = readings[0].copy()
        row[:3] = np.nan  # no gyro reading
        q_ref, w_ref, p_ref = REF._reference_step(
            q,
            w,
            p,
            ("fss", "fes"),
            [readings[0, 3:5], readings[0, 5:7]],
            sun,
            nadir,
            underweighting=True,
        )
        q1, w1, p1 = (np.asarray(x) for x in run(q, w, p, row, sun, nadir))
        assert REF._angle(q1, q_ref) < 1e-9
        np.testing.assert_allclose(w1, w_ref, atol=1e-9)
        np.testing.assert_allclose(p1, p_ref, atol=1e-8 * np.abs(p_ref).max())
        assert REF._angle(np.asarray(plain(q, w, p, row, sun, nadir)[0]), q_ref) > 1e-5


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_default_acquires_the_160_deg_run_quickly(backend: str, kind: str) -> None:
    """Seed 58 off boresight, 30 ticks, with the default and with the switch off."""
    scenario = REF._scenario(58, 1.0, 300, True)
    history, _ = REF._run(_step(backend, kind, None), scenario, 30)
    assert REF._first_tick_below(history, 0, 1.0) <= 6
    assert history[29, 0] < 0.2
    assert history[29, 1] < reference.CHI2_6_99

    history, _ = REF._run(_step(backend, kind, False), scenario, 30)
    assert REF._first_tick_below(history, 0, 1.0) > 30
    assert history[29, 0] > 5.0
    assert history[29, 1] > 1e3 * reference.CHI2_6_99


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_off_boresight_runs_acquire_by_tick_30(backend: str, kind: str) -> None:
    """The 20 off-boresight seeds with the default: all below 1 deg at tick 30."""
    run = _step(backend, kind, None)
    errors: list[float] = []
    nees: list[float] = []
    for seed in range(reference.SEEDS):
        history, _ = REF._run(run, REF._scenario(seed, 1.0, 300, True), 30)
        errors.append(float(history[29, 0]))
        nees.append(float(history[29, 1]))
    assert max(errors) < 1.0
    # Measured: three runs above the 99% bound (four with the switch off).
    assert int(np.sum(np.array(nees) > reference.CHI2_6_99)) <= 3
    assert 2.0 < np.median(nees) < 9.0
