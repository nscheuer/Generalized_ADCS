"""Prepared sensor configuration and compiled sampling at subsystem ticks."""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numba import njit

from GenADCS.backends.python.bias.bias import advance_bias
from GenADCS.backends.python.dynamics.third_body_model.lunisolar import (
    MOON_MU_M3_S2,
    SUN_MU_M3_S2,
    lunisolar_acceleration,
)
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import (
    BODY_MOON,
    BODY_SUN,
    SUN_RADIUS_M,
    eclipse_state,
    ephemeris_position,
)
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    gravity_acceleration_inertial_m_s2,
)
from GenADCS.backends.python.environment.magnetic_field_model.chaos8.chaos8 import (
    chaos8_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14 import (
    igrf14_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm import (
    wmm_field_inertial_tesla,
)
from GenADCS.backends.python.environment.star_catalogue.kernels import (
    count_visible_stars,
    in_forward_cone,
    sensor_boresight_inertial,
)
from GenADCS.backends.python.environment.star_catalogue.star_catalogue import (
    EARTH_RADIUS_M as STAR_EARTH_RADIUS_M,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    rotate_inertial_to_sensor,
)
from GenADCS.backends.python.helpers.math.time._time_grid import GRID_RTOL
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.python.helpers.math.vector import skew
from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    _derivative,  # pyright: ignore[reportPrivateUsage] -- sensor sampling shares the compiled dynamics kernel.
    _Runtime,  # pyright: ignore[reportPrivateUsage] -- sensor sampling consumes this internal compiled runtime record.
)
from GenADCS.backends.shared._runtime_spec import (
    EST_EKF,
    MAGNETIC_IGRF14,
    MAGNETIC_WMM,
    POSITION,
    QUATERNION,
    RATES,
    SENSOR_AUTONOMOUS_STAR_TRACKER,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_GNSS,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
    SENSOR_NAMES,
    VELOCITY,
    WIDTHS,
)
from GenADCS.backends.shared.sensor_records import (
    CoarseSun,
    FineDirection,
    Receiver,
    StarTracker,
    VectorSensor,
    lower_sensors,
)
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields

from .kernels import (
    earthshine_measurement,
    fine_direction_available,
    fine_direction_expected,
    fine_direction_measurement,
    gnss_measurement,
    rate_measurement,
    scalar_sun_measurement,
    star_tracker_earth_excluded,
    star_tracker_measurement,
    star_tracker_sun_excluded,
    vector_measurement,
)
from .sensor_config import SensorConfig

DEFAULT_SEED = np.uint64(0)
# Philox stream of sensor ``i``'s bias random walk is ``BIAS_STREAM + i``;
# measurement noise uses stream ``i``.
BIAS_STREAM = 0x80000000

# A fine Sun or Earth sensor reading is expected when the estimate puts the
# target inside the field of view by this many predicted standard deviations.
EXPECTED_READING_MARGIN_SIGMA = 3.0
# Bit of the estimator flags that requests ``expected_reading_missing``.
EXPECTED_READING_FLAG = log_fields.LOG_MISSING
# Bit of the estimator flags that requests ``skipped_measurements``.
SKIPPED_MEASUREMENTS_FLAG = log_fields.LOG_SKIPPED


def prepare_sensors(sensors: Sequence[object], environment: Environment) -> SensorConfig:
    """Convert heterogeneous Python sensor objects to fixed numeric arrays once."""
    n = len(sensors)
    code = np.empty(n, np.int64)
    orientation = np.zeros((n, 4))
    misalignment = np.zeros((n, 4))
    bias = np.zeros((n, 6))
    chol = np.zeros((n, 6, 6))
    normal = np.zeros((n, 3))
    fov = np.zeros((n, 2))
    scalars = np.zeros((n, 3))  # saturation, sensitivity, noise std
    enabled = np.empty(n, np.bool_)
    offsets = np.empty(n, np.int64)
    counts = np.zeros(len(SENSOR_NAMES), np.int64)
    for i, record in enumerate(lower_sensors(sensors)):
        kind = record.kind
        code[i] = kind
        offsets[i] = counts[kind]
        counts[kind] += WIDTHS[kind]
        enabled[i] = record.enabled
        if not isinstance(record, Receiver):
            orientation[i] = record.orientation
            misalignment[i] = record.misalignment
        if not isinstance(record, StarTracker):
            bias[i, : WIDTHS[kind]] = record.bias
        if isinstance(record, CoarseSun):
            normal[i] = record.normal
            scalars[i] = record.saturation_value, record.sensitivity, record.noise_std
            fov[i, 0] = record.fov_half_angle
            continue
        size = len(record.noise_cholesky)
        chol[i, :size, :size] = record.noise_cholesky
        if isinstance(record, VectorSensor):
            scalars[i, 0] = record.saturation_value
        elif isinstance(record, FineDirection):
            fov[i] = record.fov_half_angles
        elif isinstance(record, StarTracker):
            fov[i] = record.fov_half_angle, record.earth_limb_margin
    if np.any(code == SENSOR_MAGNETOMETER) and environment.magnetic_field is None:
        raise ValueError("magnetometer requires an environment magnetic model")
    if (
        np.any(
            (code == SENSOR_AUTONOMOUS_STAR_TRACKER)
            | (code == SENSOR_COARSE_SUN_SENSOR)
            | (code == SENSOR_FINE_SUN_SENSOR)
        )
        and environment.ephemeris is None
    ):
        raise ValueError("Sun and star tracker sensors require an ephemeris")
    starts = np.zeros(len(SENSOR_NAMES), np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    for i in range(n):
        offsets[i] += starts[code[i]]
    return SensorConfig(
        code,
        orientation,
        misalignment,
        bias,
        chol,
        normal,
        fov,
        scalars,
        enabled,
        offsets,
        counts,
        starts,
    )


# Truth-side sensor error models and their state for one run: drift rate,
# random-walk rate, lower and upper bounds, scale-factor error and current
# bias (all ``(n, 6)``), then the last sampled tick and the tick interval in
# seconds (one element each), then each coarse Sun sensor's earthshine
# parameters ``[albedo, earth_radius]`` (``(n, 2)``, zero albedo for others),
# then the star-tracker gates: per sensor ``[min_stars, star_fov_half_angle,
# moon_exclusion_half_angle]`` ``(n, 3)``, the ``[start, count]`` rows of its
# catalogue ``(n, 2)``, and all catalogues stacked ``(N, 3)``.
SensorErrors = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


def prepare_sensor_errors(
    sensors: Sequence[object], interval_seconds: float, environment: Environment | None = None
) -> SensorErrors:
    """Pack each sensor's bias model and its initial bias for one simulation run.

    The arrays are the truth side only: estimators read the bias
    their own model satellite has (zero by default). ``sample_sensors`` advances the
    current bias in place, so prepare a fresh tuple for every run. Earthshine
    (a coarse Sun sensor's ``albedo``) is truth-side too, so it is only
    sampled when these arrays are passed.
    """
    n = len(sensors)
    drift = np.zeros((n, 6))
    std = np.zeros((n, 6))
    lower = np.full((n, 6), -np.inf)
    upper = np.full((n, 6), np.inf)
    scale = np.zeros((n, 6))
    current = np.zeros((n, 6))
    star_gate = np.zeros((n, 3))
    star_rows = np.zeros((n, 2), np.int64)
    star_blocks = []
    star_total = 0
    earthshine = np.zeros((n, 2))
    for i, record in enumerate(lower_sensors(sensors)):
        if isinstance(record, CoarseSun):
            earthshine[i] = record.albedo, record.earth_radius
        if isinstance(record, StarTracker):
            star_gate[i] = (
                record.min_stars,
                record.star_fov_half_angle,
                record.moon_exclusion_half_angle,
            )
            if record.min_stars > 0:
                catalogue = record.star_catalogue
                if (
                    record.use_environment_catalogue
                    and environment is not None
                    and environment.star_catalogue is not None
                ):
                    catalogue = environment.star_catalogue
                directions = np.asarray(catalogue.directions, dtype=np.float64).reshape(-1, 3)
                star_rows[i] = star_total, directions.shape[0]
                star_blocks.append(directions)
                star_total += directions.shape[0]
            continue
        width = WIDTHS[record.kind]
        model = record.bias_model
        current[i, :width] = model.bias
        drift[i, :width] = model.drift_rate
        std[i, :width] = model.std_bias
        lower[i, :width], upper[i, :width] = model.bounds
        scale[i, :width] = model.scale_factor_error
    return (
        drift,
        std,
        lower,
        upper,
        scale,
        current,
        np.full(1, -1, np.int64),
        np.full(1, float(interval_seconds)),
        earthshine,
        star_gate,
        star_rows,
        np.ascontiguousarray(np.vstack(star_blocks)) if star_blocks else np.zeros((0, 3)),
    )


@njit(cache=True, nogil=True)
def advance_sensor_errors(sensor_errors: SensorErrors, seed: int | np.uint64, tick: int) -> None:
    """Advance every sensor's bias to ``tick``; the first sampled tick keeps the initial bias."""
    drift, std, lower, upper = (
        sensor_errors[0],
        sensor_errors[1],
        sensor_errors[2],
        sensor_errors[3],
    )
    current, last_tick, interval = sensor_errors[5], sensor_errors[6], sensor_errors[7]
    previous = last_tick[0]
    if previous < 0:
        last_tick[0] = tick
        return
    if tick <= previous:
        return
    dt_seconds = (tick - previous) * interval[0]
    for i in range(current.shape[0]):
        if np.any(drift[i]) or np.any(std[i]):
            current[i] = advance_bias(
                current[i],
                drift[i],
                std[i],
                lower[i],
                upper[i],
                dt_seconds,
                standard_normals(seed, tick, BIAS_STREAM + i, 6),
            )
    last_tick[0] = tick


def sensor_bias_history(
    sensors: Sequence[object], interval_seconds: float, seed: int, ticks: np.ndarray
) -> np.ndarray:
    """True bias of every sensor at the given ADCS ``ticks``, one row each, in sensor order.

    The bias depends only on the sensor's bias model, ``seed`` and the tick, and
    the three backends draw the same random numbers. A run of any backend can
    therefore be evaluated afterwards. ``ticks`` must not decrease.
    """
    errors = prepare_sensor_errors(sensors, interval_seconds)
    used = np.zeros(errors[5].shape, dtype=np.bool_)
    for i, sensor in enumerate(sensors):
        # A star tracker applies no bias, so its three columns stay zero.
        used[i, : np.size(cast(Any, sensor).bias)] = True
    history = np.empty((ticks.size, *used.shape))
    # As in simulate(): a member seed can exceed int64, which compiled code rejects.
    _record_biases(errors, np.uint64(seed), ticks, history)
    return history[:, used]


@njit(cache=True, nogil=True)
def _record_biases(
    sensor_errors: SensorErrors, seed: np.uint64, ticks: np.ndarray, history: np.ndarray
) -> None:
    tick = 0
    advance_sensor_errors(sensor_errors, seed, tick)
    for row in range(ticks.size):
        while tick < ticks[row]:
            tick += 1
            advance_sensor_errors(sensor_errors, seed, tick)
        history[row] = sensor_errors[5]


@njit(cache=True, nogil=True)
def _scaled_bias(bias: np.ndarray, scale: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    """Bias plus the scale-factor error of the unsaturated ideal value."""
    result = bias.copy()
    result[: ideal.size] += scale[: ideal.size] * ideal
    return result


@njit(cache=True, nogil=True)
def sample_sensors(
    y: np.ndarray,
    jd: float,
    p: _Runtime,
    config: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int | np.uint64 = DEFAULT_SEED,
    tick: int = 0,
    sensor_errors: SensorErrors | None = None,
    ignore_thruster_force: bool = False,
) -> None:
    """Write every sensor's clean and noisy values into preallocated rows.

    With ``sensor_errors`` the truth bias follows each sensor's bias model
    (drift, random walk, scale factor), coarse Sun sensors with an albedo
    see earthshine and star trackers apply their Moon and ``min_stars`` gates;
    without it the configured bias is constant and only the Earth and Sun
    exclusion cones apply.
    """
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        normal,
        fov,
        scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = config
    if sensor_errors is not None:
        advance_sensor_errors(sensor_errors, seed, tick)
        scale = sensor_errors[4]
        bias = sensor_errors[5]
        albedo = sensor_errors[8]
        star_gate = sensor_errors[9]
        star_rows = sensor_errors[10]
        star_directions = sensor_errors[11]
    else:
        scale = np.zeros((0, 6))
        star_gate = np.zeros((0, 3))
        star_rows = np.zeros((0, 2), np.int64)
        star_directions = np.zeros((0, 3))
        albedo = np.zeros((0, 2))
    q, w, pos, vel = y[QUATERNION], y[RATES], y[POSITION], y[VELOCITY]
    sun = np.zeros(3)
    sun_dir = np.zeros(3)
    illumination = 0.0
    field = np.zeros(3)
    specific = np.zeros(3)
    if p.ephemeris_segments.size and (2 in code or 3 in code or 4 in code):
        sun_position = 1000.0 * ephemeris_position(
            BODY_SUN,
            utc_jd_to_tdb_jd(jd),
            p.ephemeris_segments,
            p.ephemeris_times,
            p.ephemeris_data,
        )
        sun = sun_position - pos
        sun_norm = np.sqrt(np.dot(sun, sun))
        if sun_norm > 0.0:
            sun_dir = sun / sun_norm
        illumination, _, _ = eclipse_state(pos, sun_position, p.radius, SUN_RADIUS_M)
    # The Moon is looked up only when a star tracker gates on it or on stars.
    moon = np.zeros(3)
    if (
        p.ephemeris_segments.size
        and star_gate.shape[0] > 0
        and np.any((star_gate[:, 0] > 0.0) | (star_gate[:, 2] > 0.0))
    ):
        moon = (
            1000.0
            * ephemeris_position(
                BODY_MOON,
                utc_jd_to_tdb_jd(jd),
                p.ephemeris_segments,
                p.ephemeris_times,
                p.ephemeris_data,
            )
            - pos
        )
    if 1 in code:
        if p.magnetic_kind == MAGNETIC_IGRF14:
            field = igrf14_field_inertial_tesla(
                pos, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_WMM:
            field = wmm_field_inertial_tesla(
                pos, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        else:
            field = chaos8_field_inertial_tesla(
                pos,
                jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
    if 7 in code:
        gravity = gravity_acceleration_inertial_m_s2(pos, jd, p.mu, p.radius, p.zonals)
        specific = _derivative(y, jd, p, None, ignore_thruster_force)[10:13] - gravity
        if p.third_body:
            # Lunisolar attraction is gravitational: a free-falling
            # accelerometer does not sense it.
            tdb_jd = utc_jd_to_tdb_jd(jd)
            sun_body = 1000.0 * ephemeris_position(
                BODY_SUN, tdb_jd, p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
            )
            moon_body = 1000.0 * ephemeris_position(
                BODY_MOON, tdb_jd, p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
            )
            specific -= lunisolar_acceleration(
                pos, sun_body, moon_body, SUN_MU_M3_S2, MOON_MU_M3_S2
            )
    for i in range(code.size):
        kind = code[i]
        offset = offsets[i]
        if not enabled[i]:
            continue
        ori = orientation[i]
        mis = misalignment[i]
        b = bias[i]
        scaled = scale.shape[0] > 0 and np.any(scale[i])
        c = chol[i]
        s = scalars[i]
        draw_count = 3
        if kind == SENSOR_COARSE_SUN_SENSOR:
            draw_count = 1
        elif kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
            draw_count = 2
        elif kind == SENSOR_GNSS:
            draw_count = 6
        draw = standard_normals(seed, tick, i, draw_count)
        if kind == SENSOR_GYROSCOPE:
            a = rate_measurement(w, ori, mis, b[:3], c[:3, :3], s[0], False, False)
            if scaled:
                b = _scaled_bias(
                    b,
                    scale[i],
                    rate_measurement(w, ori, mis, b[:3], c[:3, :3], np.inf, False, False),
                )
            v = rate_measurement(w, ori, mis, b[:3], c[:3, :3], s[0], True, True, draw)
        elif kind == SENSOR_MAGNETOMETER:
            a = vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], s[0], False, False)
            if scaled:
                b = _scaled_bias(
                    b,
                    scale[i],
                    vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], np.inf, False, False),
                )
            v = vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], s[0], True, True, draw)
        elif kind == SENSOR_AUTONOMOUS_STAR_TRACKER:
            if star_tracker_earth_excluded(
                -pos, q, ori, mis, fov[i, 1]
            ) or star_tracker_sun_excluded(sun, q, ori, mis, fov[i, 0]):
                continue
            if star_gate.shape[0] > 0:
                if star_gate[i, 2] > 0.0 and in_forward_cone(
                    rotate_inertial_to_sensor(moon, q, ori, mis), star_gate[i, 2]
                ):
                    continue
                needed = int(star_gate[i, 0])
                if needed > 0:
                    start = star_rows[i, 0]
                    visible = count_visible_stars(
                        star_directions[start : start + star_rows[i, 1]],
                        sensor_boresight_inertial(q, ori, mis),
                        star_gate[i, 1],
                        pos,
                        STAR_EARTH_RADIUS_M,
                        moon,
                        needed,
                    )
                    if visible < needed:
                        continue
            a = star_tracker_measurement(q, ori, mis, c[:3, :3], False)
            v = star_tracker_measurement(q, ori, mis, c[:3, :3], True, draw)
        elif kind == SENSOR_COARSE_SUN_SENSOR:
            if illumination <= 0.0:
                clean[offset] = np.nan
                reading[offset] = np.nan
                continue
            earthshine = 0.0
            if albedo.shape[0] > 0 and albedo[i, 0] > 0.0:
                earthshine = earthshine_measurement(
                    sun + pos,
                    pos,
                    q,
                    ori,
                    mis,
                    normal[i],
                    s[1],
                    albedo[i, 0],
                    albedo[i, 1],
                    fov[i, 0],
                )
            a = np.array(
                [
                    scalar_sun_measurement(
                        sun_dir,
                        q,
                        ori,
                        mis,
                        normal[i],
                        s[1],
                        b[0],
                        s[2],
                        s[0],
                        False,
                        False,
                        None,
                        earthshine,
                        fov[i, 0],
                    )
                ]
            )
            if scaled:
                b = _scaled_bias(
                    b,
                    scale[i],
                    np.array(
                        [
                            scalar_sun_measurement(
                                sun_dir,
                                q,
                                ori,
                                mis,
                                normal[i],
                                s[1],
                                b[0],
                                s[2],
                                np.inf,
                                False,
                                False,
                                None,
                                earthshine,
                                fov[i, 0],
                            )
                        ]
                    ),
                )
            v = np.array(
                [
                    scalar_sun_measurement(
                        sun_dir,
                        q,
                        ori,
                        mis,
                        normal[i],
                        s[1],
                        b[0],
                        s[2],
                        s[0],
                        True,
                        True,
                        draw,
                        earthshine,
                        fov[i, 0],
                    )
                ]
            )
        elif kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
            direction = sun if kind == SENSOR_FINE_SUN_SENSOR else -pos
            if not fine_direction_available(
                direction,
                q,
                ori,
                mis,
                fov[i],
                True,
                illumination > 0 if kind == SENSOR_FINE_SUN_SENSOR else True,
            ):
                continue
            a = fine_direction_measurement(direction, q, ori, mis, b[:2], c[:2, :2], False, False)
            if scaled:
                b = _scaled_bias(b, scale[i], a)
            v = fine_direction_measurement(
                direction, q, ori, mis, b[:2], c[:2, :2], True, True, draw
            )
        elif kind == SENSOR_GNSS:
            a = gnss_measurement(pos, vel, b, c, False, False)
            if scaled:
                b = _scaled_bias(b, scale[i], a)
            v = gnss_measurement(pos, vel, b, c, True, True, draw)
        else:
            a = vector_measurement(specific, q, ori, mis, b[:3], c[:3, :3], s[0], False, False)
            if scaled:
                b = _scaled_bias(
                    b,
                    scale[i],
                    vector_measurement(
                        specific, q, ori, mis, b[:3], c[:3, :3], np.inf, False, False
                    ),
                )
            v = vector_measurement(specific, q, ori, mis, b[:3], c[:3, :3], s[0], True, True, draw)
        clean[offset : offset + a.size] = a
        reading[offset : offset + v.size] = v


# ---------------------------------------------------------------------------
# Per-sensor leaf kernels and Python dispatcher (compile only active kinds)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _sun_conditions(
    pos: np.ndarray, jd: float, p: _Runtime
) -> tuple[np.ndarray, np.ndarray, float]:
    sun_position = 1000.0 * ephemeris_position(
        BODY_SUN,
        utc_jd_to_tdb_jd(jd),
        p.ephemeris_segments,
        p.ephemeris_times,
        p.ephemeris_data,
    )
    sun = sun_position - pos
    sun_norm = np.sqrt(np.dot(sun, sun))
    sun_dir = sun / sun_norm if sun_norm > 0.0 else np.zeros(3)
    illumination, _, _ = eclipse_state(pos, sun_position, p.radius, SUN_RADIUS_M)
    return sun, sun_dir, illumination


@njit(cache=True, nogil=True)
def _moon_offset(pos: np.ndarray, jd: float, p: _Runtime) -> np.ndarray:
    return (
        1000.0
        * ephemeris_position(
            BODY_MOON,
            utc_jd_to_tdb_jd(jd),
            p.ephemeris_segments,
            p.ephemeris_times,
            p.ephemeris_data,
        )
        - pos
    )


@njit(cache=True, nogil=True)
def _specific_force(
    y: np.ndarray, jd: float, p: _Runtime, ignore_thruster_force: bool
) -> np.ndarray:
    pos = y[POSITION]
    gravity = gravity_acceleration_inertial_m_s2(pos, jd, p.mu, p.radius, p.zonals)
    specific = _derivative(y, jd, p, None, ignore_thruster_force)[10:13] - gravity
    if p.third_body:
        tdb_jd = utc_jd_to_tdb_jd(jd)
        sun_body = 1000.0 * ephemeris_position(
            BODY_SUN, tdb_jd, p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
        )
        moon_body = 1000.0 * ephemeris_position(
            BODY_MOON, tdb_jd, p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
        )
        specific -= lunisolar_acceleration(pos, sun_body, moon_body, SUN_MU_M3_S2, MOON_MU_M3_S2)
    return specific


@njit(cache=True, nogil=True)
def _sample_gyro_into(
    w: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    c: np.ndarray,
    sat: float,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    draw = standard_normals(seed, tick, sensor_idx, 3)
    a = rate_measurement(w, ori, mis, b[:3], c[:3, :3], sat, False, False)
    if scaled:
        b = _scaled_bias(
            b, scale_row, rate_measurement(w, ori, mis, b[:3], c[:3, :3], np.inf, False, False)
        )
    v = rate_measurement(w, ori, mis, b[:3], c[:3, :3], sat, True, True, draw)
    clean_slice[:] = a
    reading_slice[:] = v


@njit(cache=True, nogil=True)
def _sample_mag_into(
    field: np.ndarray,
    q: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    c: np.ndarray,
    sat: float,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    draw = standard_normals(seed, tick, sensor_idx, 3)
    a = vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], sat, False, False)
    if scaled:
        b = _scaled_bias(
            b,
            scale_row,
            vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], np.inf, False, False),
        )
    v = vector_measurement(field, q, ori, mis, b[:3], c[:3, :3], sat, True, True, draw)
    clean_slice[:] = a
    reading_slice[:] = v


@njit(cache=True, nogil=True)
def _sample_star_tracker_into(
    pos: np.ndarray,
    q: np.ndarray,
    sun: np.ndarray,
    moon: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    c: np.ndarray,
    fov_row: np.ndarray,
    has_gate: bool,
    gate_row: np.ndarray,
    star_row: np.ndarray,
    star_directions: np.ndarray,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    if star_tracker_earth_excluded(-pos, q, ori, mis, fov_row[1]) or star_tracker_sun_excluded(
        sun, q, ori, mis, fov_row[0]
    ):
        return
    if has_gate:
        if gate_row[2] > 0.0 and in_forward_cone(
            rotate_inertial_to_sensor(moon, q, ori, mis), gate_row[2]
        ):
            return
        needed = int(gate_row[0])
        if needed > 0:
            start = star_row[0]
            visible = count_visible_stars(
                star_directions[start : start + star_row[1]],
                sensor_boresight_inertial(q, ori, mis),
                gate_row[1],
                pos,
                STAR_EARTH_RADIUS_M,
                moon,
                needed,
            )
            if visible < needed:
                return
    draw = standard_normals(seed, tick, sensor_idx, 3)
    clean_slice[:] = star_tracker_measurement(q, ori, mis, c[:3, :3], False)
    reading_slice[:] = star_tracker_measurement(q, ori, mis, c[:3, :3], True, draw)


@njit(cache=True, nogil=True)
def _sample_css_into(
    sun: np.ndarray,
    sun_dir: np.ndarray,
    illumination: float,
    pos: np.ndarray,
    q: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    normal_row: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    s: np.ndarray,
    fov_half: float,
    has_albedo: bool,
    albedo_row: np.ndarray,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    if illumination <= 0.0:
        clean_slice[0] = np.nan
        reading_slice[0] = np.nan
        return
    earthshine = 0.0
    if has_albedo and albedo_row[0] > 0.0:
        earthshine = earthshine_measurement(
            sun + pos,
            pos,
            q,
            ori,
            mis,
            normal_row,
            s[1],
            albedo_row[0],
            albedo_row[1],
            fov_half,
        )
    draw = standard_normals(seed, tick, sensor_idx, 1)
    a_val = scalar_sun_measurement(
        sun_dir,
        q,
        ori,
        mis,
        normal_row,
        s[1],
        b[0],
        s[2],
        s[0],
        False,
        False,
        None,
        earthshine,
        fov_half,
    )
    if scaled:
        # The scale factor acts on the unsaturated reading.
        unsaturated = scalar_sun_measurement(
            sun_dir,
            q,
            ori,
            mis,
            normal_row,
            s[1],
            b[0],
            s[2],
            np.inf,
            False,
            False,
            None,
            earthshine,
            fov_half,
        )
        b = _scaled_bias(b, scale_row, np.array([unsaturated]))
    v_val = scalar_sun_measurement(
        sun_dir,
        q,
        ori,
        mis,
        normal_row,
        s[1],
        b[0],
        s[2],
        s[0],
        True,
        True,
        draw,
        earthshine,
        fov_half,
    )
    clean_slice[0] = a_val
    reading_slice[0] = v_val


@njit(cache=True, nogil=True)
def _sample_fine_dir_into(
    direction: np.ndarray,
    sun_lit: bool,
    q: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    c: np.ndarray,
    fov_row: np.ndarray,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    if not fine_direction_available(direction, q, ori, mis, fov_row, True, sun_lit):
        return
    draw = standard_normals(seed, tick, sensor_idx, 2)
    a = fine_direction_measurement(direction, q, ori, mis, b[:2], c[:2, :2], False, False)
    if scaled:
        b = _scaled_bias(b, scale_row, a)
    v = fine_direction_measurement(direction, q, ori, mis, b[:2], c[:2, :2], True, True, draw)
    clean_slice[:] = a
    reading_slice[:] = v


@njit(cache=True, nogil=True)
def _sample_gnss_into(
    pos: np.ndarray,
    vel: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    c: np.ndarray,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    draw = standard_normals(seed, tick, sensor_idx, 6)
    a = gnss_measurement(pos, vel, b, c, False, False)
    if scaled:
        b = _scaled_bias(b, scale_row, a)
    v = gnss_measurement(pos, vel, b, c, True, True, draw)
    clean_slice[:] = a
    reading_slice[:] = v


@njit(cache=True, nogil=True)
def _sample_accel_into(
    specific: np.ndarray,
    q: np.ndarray,
    ori: np.ndarray,
    mis: np.ndarray,
    b: np.ndarray,
    scale_row: np.ndarray,
    scaled: bool,
    c: np.ndarray,
    sat: float,
    seed: np.uint64,
    tick: int,
    sensor_idx: int,
    clean_slice: np.ndarray,
    reading_slice: np.ndarray,
) -> None:
    draw = standard_normals(seed, tick, sensor_idx, 3)
    a = vector_measurement(specific, q, ori, mis, b[:3], c[:3, :3], sat, False, False)
    if scaled:
        b = _scaled_bias(
            b,
            scale_row,
            vector_measurement(specific, q, ori, mis, b[:3], c[:3, :3], np.inf, False, False),
        )
    v = vector_measurement(specific, q, ori, mis, b[:3], c[:3, :3], sat, True, True, draw)
    clean_slice[:] = a
    reading_slice[:] = v


def _magnetic_field_py(pos: np.ndarray, jd: float, p: _Runtime) -> np.ndarray:
    if p.magnetic_kind == MAGNETIC_IGRF14:
        return igrf14_field_inertial_tesla(pos, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h)
    if p.magnetic_kind == MAGNETIC_WMM:
        return wmm_field_inertial_tesla(pos, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h)
    return chaos8_field_inertial_tesla(
        pos,
        jd,
        p.magnetic_times,
        p.magnetic_g,
        p.magnetic_h,
        p.magnetic_static_g,
        p.magnetic_static_h,
        p.magnetic_include_static,
    )


def sample_sensors_py(
    y: np.ndarray,
    jd: float,
    p: _Runtime,
    config: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int | np.uint64 = DEFAULT_SEED,
    tick: int = 0,
    sensor_errors: SensorErrors | None = None,
    ignore_thruster_force: bool = False,
) -> None:
    """Python dispatcher that compiles only the sensor kinds and env models present."""
    (
        code,
        orientation,
        misalignment,
        bias,
        chol,
        normal,
        fov,
        scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = config
    n = code.size
    if n == 0:
        return
    u_seed = np.uint64(seed)
    if sensor_errors is not None:
        # A bias keeps evolving while its sensor is off.
        advance_sensor_errors(sensor_errors, u_seed, tick)
    if not np.any(enabled):
        return
    if sensor_errors is not None:
        scale = sensor_errors[4]
        bias = sensor_errors[5]
        albedo = sensor_errors[8]
        star_gate = sensor_errors[9]
        star_rows = sensor_errors[10]
        star_directions = sensor_errors[11]
        has_scale = True
        has_albedo = True
        has_gate = True
    else:
        scale = _EMPTY_SCALE
        albedo = _ZERO2
        star_gate = _ZERO3
        star_rows = _ZERO2_I
        star_directions = _EMPTY_DIRS
        has_scale = False
        has_albedo = False
        has_gate = False
    empty_scale = _EMPTY_SCALE
    q = y[QUATERNION]
    w = y[RATES]
    pos = y[POSITION]
    vel = y[VELOCITY]
    active_codes = {int(code[i]) for i in range(n) if enabled[i]}
    need_sun = p.ephemeris_segments.size > 0 and bool(
        active_codes
        & {SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR, SENSOR_FINE_SUN_SENSOR}
    )
    if need_sun:
        sun, sun_dir, illumination = _sun_conditions(pos, jd, p)
    else:
        sun = _ZERO3
        sun_dir = _ZERO3
        illumination = 0.0
    need_moon = (
        p.ephemeris_segments.size > 0
        and SENSOR_AUTONOMOUS_STAR_TRACKER in active_codes
        and has_gate
        and star_gate.shape[0] > 0
        and bool(np.any((star_gate[:, 0] > 0.0) | (star_gate[:, 2] > 0.0)))
    )
    moon = _moon_offset(pos, jd, p) if need_moon else _ZERO3
    field = _magnetic_field_py(pos, jd, p) if SENSOR_MAGNETOMETER in active_codes else _ZERO3
    specific = _specific_force(y, jd, p, ignore_thruster_force) if 7 in active_codes else _ZERO3
    for i in range(n):
        if not enabled[i]:
            continue
        kind = int(code[i])
        off = int(offsets[i])
        b = bias[i]
        srow = scale[i] if has_scale else empty_scale
        scaled = has_scale and bool(np.any(srow))
        ori = orientation[i]
        mis = misalignment[i]
        c = chol[i]
        s = scalars[i]
        if kind == SENSOR_GYROSCOPE:
            _sample_gyro_into(
                w,
                ori,
                mis,
                b,
                srow,
                scaled,
                c,
                s[0],
                u_seed,
                tick,
                i,
                clean[off : off + 3],
                reading[off : off + 3],
            )
        elif kind == SENSOR_MAGNETOMETER:
            _sample_mag_into(
                field,
                q,
                ori,
                mis,
                b,
                srow,
                scaled,
                c,
                s[0],
                u_seed,
                tick,
                i,
                clean[off : off + 3],
                reading[off : off + 3],
            )
        elif kind == SENSOR_AUTONOMOUS_STAR_TRACKER:
            _sample_star_tracker_into(
                pos,
                q,
                sun,
                moon,
                ori,
                mis,
                c,
                fov[i],
                has_gate,
                star_gate[i] if has_gate else _ZERO3,
                star_rows[i] if has_gate else _ZERO2_I,
                star_directions if has_gate else _EMPTY_DIRS,
                u_seed,
                tick,
                i,
                clean[off : off + 4],
                reading[off : off + 4],
            )
        elif kind == SENSOR_COARSE_SUN_SENSOR:
            _sample_css_into(
                sun,
                sun_dir,
                illumination,
                pos,
                q,
                ori,
                mis,
                normal[i],
                b,
                srow,
                scaled,
                s,
                fov[i, 0],
                has_albedo,
                albedo[i] if has_albedo else _ZERO2,
                u_seed,
                tick,
                i,
                clean[off : off + 1],
                reading[off : off + 1],
            )
        elif kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
            is_sun = kind == SENSOR_FINE_SUN_SENSOR
            direction = sun if is_sun else -pos
            _sample_fine_dir_into(
                direction,
                (illumination > 0.0) if is_sun else True,
                q,
                ori,
                mis,
                b,
                srow,
                scaled,
                c,
                fov[i],
                u_seed,
                tick,
                i,
                clean[off : off + 2],
                reading[off : off + 2],
            )
        elif kind == SENSOR_GNSS:
            _sample_gnss_into(
                pos,
                vel,
                b,
                srow,
                scaled,
                c,
                u_seed,
                tick,
                i,
                clean[off : off + 6],
                reading[off : off + 6],
            )
        else:
            _sample_accel_into(
                specific,
                q,
                ori,
                mis,
                b,
                srow,
                scaled,
                c,
                s[0],
                u_seed,
                tick,
                i,
                clean[off : off + 3],
                reading[off : off + 3],
            )


def attitude_references_py(
    pos: np.ndarray, jd: float, p: _Runtime, config: SensorConfig
) -> np.ndarray:
    """Python counterpart of ``attitude_references`` that compiles only active models."""
    code = config.code
    sun = _ZERO3
    illumination = 0.0
    field = _ZERO3
    if p.ephemeris_segments.size and np.any(
        (code == SENSOR_AUTONOMOUS_STAR_TRACKER)
        | (code == SENSOR_COARSE_SUN_SENSOR)
        | (code == SENSOR_FINE_SUN_SENSOR)
    ):
        sun, _, illumination = _sun_conditions(pos, jd, p)
    if np.any(code == SENSOR_MAGNETOMETER):
        field = _magnetic_field_py(pos, jd, p)
    return np.vstack((field, sun, -pos, np.array((illumination, 0.0, 0.0))))


_ZERO2 = np.zeros(2, dtype=np.float64)
_ZERO2_I = np.zeros(2, dtype=np.int64)
_ZERO3 = np.zeros(3, dtype=np.float64)
_EMPTY_SCALE = np.zeros(6, dtype=np.float64)
_EMPTY_DIRS = np.zeros((0, 3), dtype=np.float64)


def expected_reading_width(config: SensorConfig) -> int:
    """Number of fine Sun and fine Earth sensors, one diagnostic column each."""
    return int(
        np.count_nonzero(
            (config.code == SENSOR_FINE_SUN_SENSOR) | (config.code == SENSOR_FINE_EARTH_SENSOR)
        )
    )


@njit(cache=True, nogil=True)
def count_missing_expected_readings(
    estimator_kind: int,
    q: np.ndarray,
    covariance: np.ndarray,
    reading: np.ndarray,
    pos: np.ndarray,
    jd: float,
    p: _Runtime,
    config: SensorConfig,
    estimates: np.ndarray,
    index: int,
    previous_index: int = -1,
) -> None:
    """Count consecutive ticks on which an expected fine-sensor reading is missing.

    A reading is expected when the estimate ``q``, taken after this tick's
    update, puts the target inside the field of view by
    ``EXPECTED_READING_MARGIN_SIGMA`` predicted standard deviations and, for
    the Sun, the spacecraft is not in eclipse. The count of
    each fine Sun or Earth sensor, in sensor order, fills the last columns of
    ``estimates[index]``. It restarts at zero whenever a reading arrives or
    none is expected. The estimate itself is not changed.
    """
    code, orientation, misalignment = config.code, config.orientation, config.misalignment
    fov, enabled, offsets = config.fov, config.enabled, config.offsets
    width = 0
    for i in range(code.size):
        if code[i] == SENSOR_FINE_SUN_SENSOR or code[i] == SENSOR_FINE_EARTH_SENSOR:
            width += 1
    if width == 0:
        return
    if estimator_kind == EST_EKF:
        # The EKF carries a quaternion covariance; map it to the rotation error.
        jacobian = np.zeros((3, 4))
        jacobian[:, 0] = -2.0 * q[1:]
        jacobian[:, 1:] = 2.0 * (q[0] * np.eye(3) + skew(q[1:]))
        attitude_covariance = jacobian @ np.ascontiguousarray(covariance[:4, :4]) @ jacobian.T
    else:
        attitude_covariance = np.ascontiguousarray(covariance[:3, :3])
    sun = np.zeros(3)
    illumination = 0.0
    if np.any(code == SENSOR_FINE_SUN_SENSOR) and p.ephemeris_segments.size:
        sun_position = 1000.0 * ephemeris_position(
            BODY_SUN,
            utc_jd_to_tdb_jd(jd),
            p.ephemeris_segments,
            p.ephemeris_times,
            p.ephemeris_data,
        )
        sun = sun_position - pos
        illumination, _, _ = eclipse_state(pos, sun_position, p.radius, SUN_RADIUS_M)
    start = estimates.shape[1] - width
    column = start
    for i in range(code.size):
        kind = code[i]
        if kind != SENSOR_FINE_SUN_SENSOR and kind != SENSOR_FINE_EARTH_SENSOR:
            continue
        expected = fine_direction_expected(
            sun if kind == SENSOR_FINE_SUN_SENSOR else -pos,
            q,
            orientation[i],
            misalignment[i],
            fov[i],
            attitude_covariance,
            EXPECTED_READING_MARGIN_SIGMA,
            enabled[i],
            illumination > 0 if kind == SENSOR_FINE_SUN_SENSOR else True,
        )
        arrived = np.all(np.isfinite(reading[offsets[i] : offsets[i] + 2]))
        prior = index - 1 if previous_index < 0 else previous_index
        previous = estimates[prior, column] if prior >= 0 else 0.0
        if not np.isfinite(previous):
            previous = 0.0
        estimates[index, column] = previous + 1.0 if expected and not arrived else 0.0
        column += 1


@njit(cache=True, nogil=True)
def attitude_references(
    pos: np.ndarray, jd: float, p: _Runtime, config: SensorConfig
) -> np.ndarray:
    """Inertial magnetic, Sun and Earth references at a measurement epoch.

    Row 3 holds the Sun illumination fraction in its first element: zero in
    eclipse, when the Sun sensors are not sampled.
    """
    code = config.code
    sun = np.zeros(3)
    illumination = 0.0
    field = np.zeros(3)
    if (
        np.any(
            (code == SENSOR_AUTONOMOUS_STAR_TRACKER)
            | (code == SENSOR_COARSE_SUN_SENSOR)
            | (code == SENSOR_FINE_SUN_SENSOR)
        )
        and p.ephemeris_segments.size
    ):
        sun_position = 1000.0 * ephemeris_position(
            BODY_SUN,
            utc_jd_to_tdb_jd(jd),
            p.ephemeris_segments,
            p.ephemeris_times,
            p.ephemeris_data,
        )
        sun = sun_position - pos
        illumination, _, _ = eclipse_state(pos, sun_position, p.radius, SUN_RADIUS_M)
    if np.any(code == SENSOR_MAGNETOMETER):
        if p.magnetic_kind == MAGNETIC_IGRF14:
            field = igrf14_field_inertial_tesla(
                pos, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_WMM:
            field = wmm_field_inertial_tesla(
                pos, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        else:
            field = chaos8_field_inertial_tesla(
                pos,
                jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
    return np.vstack((field, sun, -pos, np.array((illumination, 0.0, 0.0))))


@njit(cache=True, nogil=True)
def sensor_ticks(times_s, dt, every):
    """Sensor tick held by each recorded row, or -1 for a row between ticks.

    A row ends whole step ``k = round(t / dt)`` when ``t`` is ``k * dt`` within
    the same rounding tolerance used to split ``tf`` into steps, and holds tick
    ``k // every`` when ``k % every == 0``. Matching the integer step keeps every
    tick on long runs. Matching seconds within ``1e-9`` misses ticks once float
    times are spaced more than ``1e-9`` s apart, past ``2**23`` s (97 days).
    """
    ticks = np.full(times_s.size, -1, dtype=np.int64)
    if every <= 0:
        return ticks
    for row in range(times_s.size):
        time = times_s[row]
        step = np.rint(time / dt)
        if abs(time - step * dt) <= GRID_RTOL * abs(time):
            whole = np.int64(step)
            if whole % every == 0:
                ticks[row] = whole // every
    return ticks
