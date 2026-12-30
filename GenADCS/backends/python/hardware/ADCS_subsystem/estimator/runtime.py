"""Small numeric dispatch boundary shared by the compiled propagators."""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import config, njit

from GenADCS.backends.python.dynamics.srp_model.projected_area import SUN_RADIUS_M
from GenADCS.backends.python.environment.atmosphere.atmospheric_model import (
    co_rotating_atmosphere_velocity,
)
from GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00 import (
    nrlmsise00_density,
)
from GenADCS.backends.python.environment.atmosphere.SMAD.smad import smad_density
from GenADCS.backends.python.environment.atmosphere.space_weather import (
    space_weather_indices,
)
from GenADCS.backends.python.environment.ephemeris import (
    BODY_SUN,
    eclipse_state,
    ephemeris_position,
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
from GenADCS.backends.python.helpers.math.time._time_grid import time_reached
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.shared._runtime_spec import (
    ATMOSPHERE_SMAD,
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_NONE,
    MAGNETIC_WMM,
)
from GenADCS.backends.shared import _runtime_spec as runtime_codes
from GenADCS.backends.shared.validation import symmetric_geometry_inertia

from .attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimator,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AttitudeTRIAD,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from .attitude_estimator.attitude_batched_ukf import step as batched_ukf_step
from .attitude_estimator.attitude_determination import (
    REQUEST_MEMORY_SIZE,
    determination_sensor_weights,
    step_determination,
    step_request,
)
from .attitude_estimator.attitude_ekf import predict_dynamics as predict_ekf
from .attitude_estimator.attitude_ekf import step as ekf_step
from .attitude_estimator.attitude_mekf import predict_dynamics as predict_mekf
from .attitude_estimator.attitude_mekf import step as mekf_step
from .attitude_estimator.attitude_mekf import step_py as mekf_step_py
from .attitude_estimator.attitude_mekf import step_with_diagnostics
from .attitude_estimator.attitude_sequential_srukf import predict_dynamics as predict_srukf
from .attitude_estimator.attitude_sequential_srukf import step as srukf_step
from .attitude_estimator.attitude_sequential_ukf import predict_dynamics as predict_ukf
from .attitude_estimator.attitude_sequential_ukf import step as ukf_step
from .attitude_estimator.augmented_attitude_mekf import _step_augmented
from .attitude_estimator.augmented_attitude_srukf import (
    _step_augmented_srukf,
    predict_sqrt_augmented,
    load_srukf_factor,
    store_srukf_factor,
)
from .attitude_estimator.augmented_attitude_ukf import (
    _step_augmented_ukf,
    predict_augmented_ukf,
)
from .attitude_estimator.augmented_process import predict_mekf as predict_augmented_mekf
from .attitude_estimator.custom import (
    CUSTOM_ESTIMATOR,
    CustomEstimator,
    CustomEstimatorRuntime,
    prepare_custom_estimator,
    step_custom_estimator,
)
from .attitude_estimator.handoff import carry_estimate_arrays, recenter_ekf_covariance
from .attitude_estimator.process_model import (
    DRAG,
    ENVIRONMENT_SIZE,
    RESIDUAL_DIPOLE,
    SRP,
    THRUSTER,
    advance_inputs,
    carry_momentum,
    constant_rate_model,
    disturbance_flags,
    process_model,
)
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.OBC_subsystem.obc_subsystem import OBCSubsystem
    from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
        RuntimeParameters,
    )


# The nopython compiler only supports matching Exception. Keep the interpreted
# path narrow so a programming error cannot masquerade as a failed estimate.
NUMERICAL_FAILURE = (
    (np.linalg.LinAlgError, ArithmeticError, ValueError)
    if getattr(config, "DISABLE_JIT", False)
    else Exception
)

_ProcessInputs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_AugmentedSpan = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# Compiled estimator kind codes, generated from tools/runtime_spec.json.
EST_NONE = runtime_codes.EST_NONE
EST_MEKF = runtime_codes.EST_MEKF
EST_EKF = runtime_codes.EST_EKF
EST_UKF = runtime_codes.EST_UKF
EST_SRUKF = runtime_codes.EST_SRUKF
EST_BATCHED_UKF = runtime_codes.EST_BATCHED_UKF
EST_AUGMENTED_MEKF = runtime_codes.EST_AUGMENTED_MEKF
EST_AUGMENTED_UKF = runtime_codes.EST_AUGMENTED_UKF
EST_AUGMENTED_SRUKF = runtime_codes.EST_AUGMENTED_SRUKF
EST_QUEST = runtime_codes.EST_QUEST
EST_TRIAD = runtime_codes.EST_TRIAD
EST_REQUEST = runtime_codes.EST_REQUEST


# The diagnostic bits a filter step records itself: attitude and rate
# covariance, innovation, innovation covariance, NIS, NEES, residual and
# gain. (Bits 1, 2 and 1024 record the estimate and the full covariance per
# tick; see ``_estimator_tick``.)
DIAGNOSTICS_MASK = log_fields.DIAGNOSTICS_MASK

_PROCESS_ESTIMATORS = (
    AttitudeMEKF,
    AttitudeEKF,
    AttitudeSequentialUKF,
    AttitudeSequentialSRUKF,
    AttitudeBatchedUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeUKF,
    AugmentedAttitudeSRUKF,
)


_ESTIMATOR_KINDS: dict[type, int] = {
    AttitudeMEKF: EST_MEKF,
    AttitudeEKF: EST_EKF,
    AttitudeSequentialUKF: EST_UKF,
    AttitudeSequentialSRUKF: EST_SRUKF,
    AttitudeBatchedUKF: EST_BATCHED_UKF,
    AugmentedAttitudeMEKF: EST_AUGMENTED_MEKF,
    AugmentedAttitudeUKF: EST_AUGMENTED_UKF,
    AugmentedAttitudeSRUKF: EST_AUGMENTED_SRUKF,
    AttitudeQUEST: EST_QUEST,
    AttitudeTRIAD: EST_TRIAD,
    AttitudeREQUEST: EST_REQUEST,
}


def prepare_estimator(
    estimator: AttitudeEstimator | None,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if estimator is None:
        return (
            EST_NONE,
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros((6, 6)),
            np.zeros((3, 3)),
        )
    if isinstance(estimator, CustomEstimator):
        return (CUSTOM_ESTIMATOR, *estimator.prepare())
    # Exact classes only: a subclass would run the built-in kernel without its overrides.
    kind = _ESTIMATOR_KINDS.get(type(estimator))
    if kind is not None:
        return (kind, *estimator.prepare())
    raise TypeError(f"unsupported estimator: {type(estimator).__name__}")


def prepare_estimator_model(
    estimator: AttitudeEstimator | None, satellite: object, runtime: object
) -> tuple:
    """Build the process-model tuple of one estimator.

    Returns the constant-rate placeholder for no estimator, for
    the determinations, and for ``propagation="constant_rate"``.
    ``runtime`` is the prepared coupled-dynamics runtime; actuator order
    matches its wheel and magnetorquer arrays. Each estimator carries its own
    propagation mode, inertia, disturbance torques and control noise.
    """
    if not isinstance(estimator, _PROCESS_ESTIMATORS) or estimator.propagation == "constant_rate":
        return constant_rate_model()
    adcs = satellite.adcs  # type: ignore[attr-defined]
    wheels = list(adcs.reaction_wheels)
    mtqs = list(adcs.magnetorquers)
    if estimator.control_noise is None:
        noise = np.array(
            [float(wheel.noise) for wheel in wheels] + [float(mtq.noise) for mtq in mtqs],
            dtype=np.float64,
        )
    else:
        noise = estimator.control_noise
        if noise.size != len(wheels) + len(mtqs):
            raise ValueError(
                "control_noise needs one entry per reaction wheel then per magnetorquer"
            )
    flags = disturbance_flags(estimator.disturbance_torques)
    if getattr(estimator, "estimate_residual_dipole", False):
        flags |= RESIDUAL_DIPOLE
    # With an estimated mechanical block, the measured wheel impulse
    # includes the rotor's acceleration. Use full inertia in the solve.
    use_impulse = any(getattr(estimator, name, False) for name in (
        "estimate_inertia", "estimate_residual_dipole", "estimate_external_torque"
    ))
    if flags & SRP and runtime.ephemeris_segments.size == 0:  # type: ignore[attr-defined]
        raise ValueError("the srp disturbance torque requires environment.ephemeris=DE421()")
    if flags & RESIDUAL_DIPOLE and runtime.magnetic_kind == MAGNETIC_NONE:  # type: ignore[attr-defined]
        raise ValueError("the residual_dipole disturbance torque requires a magnetic field model")
    inertia = runtime.inertia if estimator.inertia is None else estimator.inertia  # type: ignore[attr-defined]
    return process_model(
        1,
        flags,
        inertia,
        runtime.wheel_axes,  # type: ignore[attr-defined]
        np.zeros(len(wheels)) if use_impulse else runtime.wheel_inertias,  # type: ignore[attr-defined]
        runtime.mtq_axes,  # type: ignore[attr-defined]
        noise,
        runtime.normals,  # type: ignore[attr-defined]
        runtime.arms,  # type: ignore[attr-defined]
        runtime.areas,  # type: ignore[attr-defined]
        runtime.drag_coefficients,  # type: ignore[attr-defined]
        runtime.optical_coefficients,  # type: ignore[attr-defined]
        runtime.dipole,  # type: ignore[attr-defined]
        runtime.mu,  # type: ignore[attr-defined]
        np.cross(
            runtime.thruster_arms,  # type: ignore[attr-defined]
            runtime.thruster_axes * runtime.thruster_thrust[:, None],  # type: ignore[attr-defined]
        ),
    )


@njit(cache=True, nogil=True)
def estimator_inputs(
    model: tuple[np.ndarray, ...],
    y: np.ndarray,
    jd: float,
    p: "RuntimeParameters",
    enabled: np.ndarray,
    orbit_state: np.ndarray | None = None,
) -> _ProcessInputs:
    """Gather the process-model inputs at a sensor tick and advance the model.

    Reads the commands held since the previous control update, the selected
    wheel momentum and the environment at the tick. Call once per
    estimator update, with the model of the row being updated.
    """
    if model[0][0] != 1:
        empty = np.zeros(0)
        return (empty, empty, empty, empty)
    flags = model[0][1]
    orbit = y[runtime_codes.ORBIT] if orbit_state is None else orbit_state
    position = orbit[:3]
    environment = np.zeros(ENVIRONMENT_SIZE)
    environment[0:3] = position
    environment[3:6] = orbit[3:6]
    if flags & DRAG:
        environment[3:6] = orbit[3:6] - co_rotating_atmosphere_velocity(position, jd)
        if p.atmosphere_kind == ATMOSPHERE_SMAD:
            environment[12] = smad_density(
                position, jd, p.atmosphere_altitude_km, p.atmosphere_log_density
            )
        else:
            # With no atmosphere configured the runtime supplies 150/150/4.
            f107, f107a, ap = space_weather_indices(
                jd, p.sw_start_jd, p.sw_f107, p.sw_f107a, p.sw_ap, p.sw_pinned, p.sw_fallback
            )
            environment[12] = nrlmsise00_density(position, jd, f107, f107a, ap)
    if flags & SRP:
        sun = 1000.0 * ephemeris_position(
            BODY_SUN, utc_jd_to_tdb_jd(jd), p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
        )
        environment[9:12] = sun
        illumination, _, _ = eclipse_state(position, sun, p.radius, SUN_RADIUS_M)
        environment[13] = illumination
    environment[6:9] = np.nan
    if p.mtq_axes.shape[0] > 0 or flags & RESIDUAL_DIPOLE:
        if p.magnetic_kind == MAGNETIC_IGRF14:
            environment[6:9] = igrf14_field_inertial_tesla(
                position, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_WMM:
            environment[6:9] = wmm_field_inertial_tesla(
                position, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_CHAOS8:
            environment[6:9] = chaos8_field_inertial_tesla(
                position,
                jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
    if flags & THRUSTER:
        # The selected filter knows the issued mask and its own predicted
        # torque per thruster. Its hardware may differ from the plant.
        for i in range(p.thruster_enabled.size):
            if enabled[i]:
                environment[14:17] += model[15][i]
    n_w = p.requested_wheel.size
    commands = np.empty(n_w + p.requested_dipole.size)
    commands[:n_w] = p.requested_wheel
    commands[n_w:] = p.requested_dipole
    return advance_inputs(
        model,
        environment,
        commands,
        y[runtime_codes.BASE_SIZE : runtime_codes.BASE_SIZE + n_w].copy(),
    )


def thruster_history(
    models: tuple[tuple[np.ndarray, ...], ...],
    runtime: "RuntimeParameters",
    sensor_every: int,
    obc_every: int,
) -> np.ndarray:
    """One sensor interval of change points, shared by all selectable models.

    An OBC tick can change the torque between samples. The ADCS state
    machine runs on the sensor clock, so it needs at most one more slot.
    Row zero tracks the count and whether any filter models thrusters.
    Each boundary stores its time, whether a command was cut, the prior
    thruster mask, commands and the state including wheel momenta.
    """
    thrusters = runtime.thruster_enabled.size and any(model[0][1] & THRUSTER for model in models)
    commands = runtime.requested_wheel.size + runtime.requested_dipole.size
    if not sensor_every or not (thrusters or commands) or not any(model[0][0] for model in models):
        return np.empty((0, 0))
    slots = 1 + (1 + (sensor_every - 1) // obc_every if obc_every else 0)
    if not thrusters:
        # A cut request stays zero until the next controller update.
        slots = min(slots, commands)
    width = (
        15
        + runtime.thruster_enabled.size
        + runtime.requested_wheel.size * 2
        + runtime.requested_dipole.size
    )
    history = np.zeros((1 + slots, width))
    history[0, 1] = thrusters
    return history


@njit(cache=True, nogil=True)
def snapshot_thrusters(history: np.ndarray, runtime: "RuntimeParameters") -> np.ndarray:
    """Keep the previous mask until the active filter is known."""
    if history.size and history[0, 1]:
        return runtime.thruster_enabled.copy()
    return runtime.thruster_enabled[:0]


@njit(cache=True, nogil=True)
def end_actuator_interval(
    history: np.ndarray,
    old: np.ndarray,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    elapsed: float,
    y: np.ndarray,
    runtime: "RuntimeParameters",
    orbit_state: np.ndarray | None = None,
    measured_speed: np.ndarray | None = None,
) -> None:
    """Capture a real change before sync clears disabled commands."""
    if not history.size:
        return
    cut = False
    for i in range(rw_enabled.size):
        if not rw_enabled[i] and runtime.requested_wheel[i] != 0.0:
            cut = True
    for i in range(mtq_enabled.size):
        if not mtq_enabled[i] and runtime.requested_dipole[i] != 0.0:
            cut = True
    if not cut and (not old.size or np.array_equal(old, runtime.thruster_enabled)):
        return
    slot = int(history[0, 0]) + 1
    if slot >= history.shape[0]:
        raise RuntimeError("too many actuator changes in one sensor interval")
    history[0, 0] = slot
    row = history[slot]
    row[0] = elapsed
    row[1] = cut
    wheel_start = 2 + runtime.thruster_enabled.size
    if old.size:
        row[2:wheel_start] = old
    dipole_start = wheel_start + runtime.requested_wheel.size
    state_start = dipole_start + runtime.requested_dipole.size
    row[wheel_start:dipole_start] = runtime.requested_wheel
    row[dipole_start:state_start] = runtime.requested_dipole
    row[state_start:] = y[:row.size - state_start]
    if measured_speed is not None and measured_speed.size:
        # The next active filter converts the available speed using its own
        # inertia. Never synthesize encoder readings at intermediate steps.
        row[state_start + 13 :] = measured_speed
    if orbit_state is not None:
        # Record the navigation solution available at this change. Replaying
        # an interior boundary must not use a later GNSS fix.
        row[state_start + 7 : state_start + 13] = orbit_state


@njit(cache=True, nogil=True)
def select_actuator_changes(history: np.ndarray, process: tuple[np.ndarray, ...]) -> None:
    """Ignore boundaries that cannot affect this filter's prediction."""
    if not history.size:
        return
    if not process[0][0]:
        history[0, 0] = 0
    elif history[0, 1] and not process[0][1] & THRUSTER:
        count = 0
        for i in range(1, int(history[0, 0]) + 1):
            if history[i, 1]:  # A wheel or magnetic rod was cut too.
                count += 1
                if count != i:
                    history[count, :] = history[i, :]
        history[0, 0] = count


@njit(cache=True, nogil=True)
def held_gap_inputs(
    history: np.ndarray, runtime: "RuntimeParameters", flags: int, first: bool
) -> bool:
    """Save or compare the first span's requests across a navigation gap.

    Row zero has space for one held vector. A change coinciding with the
    recovery tick closes the previous span with its pre-change requests.
    """
    if not history.size:
        return True
    wheel = 2 + runtime.thruster_enabled.size
    dipole = wheel + runtime.requested_wheel.size
    end = dipole + runtime.requested_dipole.size
    start = 2 if flags & THRUSTER else wheel
    if history[0, 0]:
        if first:
            history[0, start:end] = history[1, start:end]
        return np.array_equal(history[0, start:end], history[1, start:end])
    if first:
        history[0, 2:wheel] = runtime.thruster_enabled
        history[0, wheel:dipole] = runtime.requested_wheel
        history[0, dipole:end] = runtime.requested_dipole
        return True
    return (
        (not flags & THRUSTER or np.array_equal(history[0, 2:wheel], runtime.thruster_enabled))
        and np.array_equal(history[0, wheel:dipole], runtime.requested_wheel)
        and np.array_equal(history[0, dipole:end], runtime.requested_dipole)
    )


@njit(cache=True, nogil=True)
def _predict_augmented_span(
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    cov: np.ndarray,
    psd: np.ndarray,
    params: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: tuple[np.ndarray, ...],
    dt: float,
    y: np.ndarray,
    augmented: _AugmentedSpan,
) -> None:
    """Advance one span with the wheel impulse already delivered in it."""
    state, aug_psd, meta, previous, factor = augmented
    if meta[1] or meta[3] or meta[5]:
        # The measured change includes rotor acceleration and any saturation.
        # This model uses full inertia and zero rotor terms. With u = -Δh / dt
        # the RK4 stages follow the ramp from h_start to h_end, applying the
        # delivered impulse exactly once through the estimator's wheel axes.
        for i in range(previous.size):
            momentum = y[runtime_codes.BASE_SIZE + i]
            if dt > 0.0:
                inputs[0][i] = (previous[i] - momentum) / dt
                inputs[1][i] = previous[i]
            previous[i] = momentum
    if dt <= 0.0:
        return
    if kind == EST_AUGMENTED_MEKF:
        q1, w1, state1, p1 = predict_augmented_mekf(
            q, w, state, cov, psd, aug_psd, meta, model, inputs, dt
        )
    else:
        # The standalone API accepts a resolved torque and momentum.
        # The simulation supplies the full model instead.
        unused = np.zeros(3)
        if kind == EST_AUGMENTED_SRUKF:
            q1, w1, state1, lower = predict_sqrt_augmented(
                q,
                w,
                state,
                load_srukf_factor(cov, factor),
                psd,
                aug_psd,
                meta,
                model[1],
                unused,
                unused,
                unused,
                dt,
                params[0],
                params[1],
                params[2],
                (model, inputs),
            )
            p1 = store_srukf_factor(lower, factor)
        else:
            q1, w1, state1, p1 = predict_augmented_ukf(
                q, w, state, cov, psd, aug_psd, meta, model[1], unused, unused, unused,
                dt, params[0], params[1], params[2], (model, inputs),
            )
    q[:] = q1
    w[:] = w1
    state[:] = state1
    cov[:, :] = p1


@njit(cache=True, nogil=True)
def _predict_span(
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    cov: np.ndarray,
    psd: np.ndarray,
    params: np.ndarray,
    model: tuple[np.ndarray, ...],
    inputs: _ProcessInputs,
    span: float,
    y: np.ndarray,
    augmented: _AugmentedSpan | None,
) -> bool:
    """Return numerical success for an already prepared subinterval.

    Numba only supports catching Exception. Keep all configuration, environment
    lookup and actuator preparation outside this numerical failure boundary.
    """
    try:
        if augmented is not None:
            _predict_augmented_span(kind, q, w, cov, psd, params, model, inputs, span, y, augmented)
        else:
            if kind == EST_MEKF:
                q[:], w[:], cov[:, :] = predict_mekf(q, w, cov, psd, span, model, inputs)
            elif kind == EST_EKF:
                q[:], w[:], cov[:, :] = predict_ekf(q, w, cov, psd, span, model, inputs)
            elif kind == EST_SRUKF:
                q[:], w[:], cov[:, :] = predict_srukf(
                    q, w, cov, psd, span, model, inputs, params[0], params[1], params[2]
                )
            else:  # Sequential and batched UKF share the same prediction.
                q[:], w[:], cov[:, :] = predict_ukf(
                    q, w, cov, psd, span, model, inputs, params[0], params[1], params[2]
                )
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def prediction_interval(
    history: np.ndarray,
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    cov: np.ndarray,
    psd: np.ndarray,
    params: np.ndarray,
    model: tuple[np.ndarray, ...],
    y: np.ndarray,
    now: float,
    jd: float,
    dt: float,
    runtime: "RuntimeParameters",
    augmented: _AugmentedSpan | None = None,
    orbit_state: np.ndarray | None = None,
    measured_wheels: bool = False,
) -> tuple[float, _ProcessInputs, bool]:
    """Predict across changes. Only the last span gets a measurement.

    A plain filter combines its final prediction with the measurement.
    For augmented dynamics, consume every span here and return dt=0 for
    the subsequent measurement. The last return value indicates success.
    A failed intermediate prediction must never reach the measurement update.
    With ``measured_wheels`` a change inside the interval has no encoder
    sample, so the next span starts from the momentum the model predicts.
    """
    count = 0
    if history.size:
        count = int(history[0, 0])
    if not count and (augmented is None or model[0][0] == 0):
        inputs = estimator_inputs(model, y, jd, runtime, runtime.thruster_enabled, orbit_state)
        return dt, inputs, True
    start = now - dt
    wheel_start = 2 + runtime.thruster_enabled.size
    c = wheel_start + runtime.requested_wheel.size + runtime.requested_dipole.size
    for i in range(1, count + 1):
        row = history[i]
        end = row[0]
        # A coincident change ends with the current fix but the previous
        # command. Earlier changes use their saved navigation solution.
        last = time_reached(end, now)
        inputs = estimator_inputs(
            model,
            row[c:],
            jd - (now - end) / 86400.0,
            runtime,
            row[2:wheel_start],
            orbit_state if last else None,
        )
        inputs[0][:] = row[wheel_start:c]
        span = (now if last else end) - start
        if last and augmented is None:
            return span, inputs, True
        rate = w.copy()
        ok = _predict_span(kind, q, w, cov, psd, params, model, inputs, span, row[c:], augmented)
        if not ok or last:
            return 0.0, inputs, ok
        if measured_wheels:
            # The boundary row holds the previous reading, not a new sample.
            carry_momentum(model, inputs, span, w - rate)
        start = end
    inputs = estimator_inputs(model, y, jd, runtime, runtime.thruster_enabled, orbit_state)
    span = dt if count == 0 else now - start
    if augmented is not None:
        ok = _predict_span(kind, q, w, cov, psd, params, model, inputs, span, y, augmented)
        return 0.0, inputs, ok
    return span, inputs, True


class EstimatorRuntime(NamedTuple):
    """Flat numeric representation of the estimators switchable at runtime.

    Row ``e`` is one estimator. Its covariance is ``p_dims[e]`` square and
    sits row-major in the first ``p_dims[e]**2`` entries of
    ``covariances[e]``; its augmented state is the first ``aug_lens[e]``
    entries of ``aug_states[e]``. Row 0 is "no estimator".
    """

    kinds: np.ndarray
    quaternions: np.ndarray
    rates: np.ndarray
    covariances: np.ndarray
    p_dims: np.ndarray
    psds: np.ndarray
    ukf_params: np.ndarray
    weights: np.ndarray
    aug_states: np.ndarray
    aug_lens: np.ndarray
    aug_psds: np.ndarray
    aug_metas: np.ndarray
    bias_maps: np.ndarray
    nom_inertias: np.ndarray
    thruster_changes: np.ndarray
    models: tuple[tuple[np.ndarray, ...], ...] = ()
    """One process-model tuple per row (see :func:`prepare_estimator_model`).

    Row ``e`` propagates its own filter with ``models[e]``: its propagation
    mode, inertia, disturbance torques and control noise. Constant-rate
    placeholders until the table is built against a satellite
    (:meth:`EstimatorTable.build_models`).
    """
    sensor_models: tuple[tuple[np.ndarray, ...], ...] = ()
    """One prepared sensor configuration per row: the row's measurement models.

    Row ``e`` predicts its readings with ``sensor_models[e]``: the mounting,
    misalignment, known bias, noise and limits of its own model satellite
    (the simulated satellite's when the row has no model). Every row shares
    the truth configuration's enable flags, so a hardware mask switches a
    sensor for all of them. Empty until the table is built against a sensor
    configuration (:meth:`EstimatorTable.to_runtime`).
    """
    wheel_axes: np.ndarray = np.zeros((1, 0, 3))
    """Reaction-wheel axes each row maps the wheel commands through."""
    mtq_axes: np.ndarray = np.zeros((1, 0, 3))
    """Magnetorquer axes each row maps the dipole commands through."""


class EstimatorLive(NamedTuple):
    """Live state of the active estimator, sized for the largest table row."""

    q: np.ndarray
    w: np.ndarray
    p: np.ndarray  # covariance, row-major in the first n**2 entries
    srukf_factor: np.ndarray  # private to this row, never part of a handoff
    aug: np.ndarray  # augmented state, first aug_len entries
    psd: np.ndarray  # 3x3 angular acceleration PSD
    mem: np.ndarray  # REQUEST memory [m, n, B, F, U, G, N, X]
    previous_wheel_momenta: np.ndarray  # shared across estimator switches
    skipped: np.ndarray  # skipped measurement updates per sensor since the start
    custom: CustomEstimatorRuntime


def _ukf_param_row(estimator: AttitudeEstimator | None) -> np.ndarray:
    """``[alpha, beta, kappa, underweighting, no_reading]`` for one estimator.

    The single source of truth for the compiled loops' UKF parameters: an
    ``AttitudeREQUEST`` holds ``[rho, 0, 0, 0, 0]`` (its memory follows the
    row in :func:`prepare_ukf_params`), the sequential filters append their
    two fine-sensor switches, the augmented UKF and SRUKF their
    underweighting switch and a zero, and every other entry carries the
    standard ``[1.0, 2.0, 0.0]`` plus two zero slots. The table stores the row
    unchanged (``np.vstack`` needs one width for all rows); the attached
    path trims it to what its loop reads.
    """
    if isinstance(estimator, AttitudeREQUEST):
        return np.array([estimator.rho, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if isinstance(estimator, (AttitudeSequentialUKF, AttitudeSequentialSRUKF)):
        return np.append(
            estimator.ukf_params,
            [
                1.0 if estimator.fine_sensor_underweighting else 0.0,
                1.0 if estimator.fine_sensor_no_reading_update else 0.0,
            ],
        )
    if isinstance(estimator, (AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)):
        return np.append(
            estimator.ukf_params,
            [1.0 if estimator.fine_sensor_underweighting else 0.0, 0.0],
        )
    if isinstance(estimator, AttitudeBatchedUKF):
        return np.append(estimator.ukf_params, [0.0, 0.0])
    return np.array([1.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _entry_determination_weights(
    estimator: AttitudeEstimator | None, sensor_count: int
) -> np.ndarray:
    """Per-sensor determination weights for one table entry.

    One weight per ADCS sensor, in sensor-list order: an ``AttitudeQUEST``
    built with ``weights`` must give exactly one per sensor; every other
    entry uses 1.0.
    """
    return determination_sensor_weights(estimator, sensor_count)


class EstimatorTable:
    """Registry that flattens ``AttitudeEstimator`` objects into Numba tables.

    Each entry keeps its own covariance size (6x6 for the six-state filters
    and the determinations, 7x7 for the EKF, larger for augmented states), so
    plain and augmented estimators can share one table. A running simulation
    switches estimators when the ADCS state machine changes mode by carrying
    the live estimate into the new entry through named blocks (see
    :func:`switch_estimator`).

    ``sensors`` are the ADCS sensors: each row holds the per-sensor weights a
    QUEST determination applies in the loop, and augmented rows name their
    sensor bias blocks from them. ``inertia`` is the satellite inertia an
    augmented filter falls back on. Augmented estimators in one table must
    share one augmented layout, because their states are recorded in shared
    result columns. Registering the same object twice returns its first index.

    Each entry owns its model satellite: the hardware that estimator assumes
    (see :meth:`set_models`). An augmented row names its sensor bias blocks
    from its own model's sensors and falls back on its own model's inertia.
    """

    def __init__(
        self,
        sensors: tuple[object, ...] | list[object] | None = None,
        inertia: np.ndarray | None = None,
        sensor_count: int | None = None,
    ) -> None:
        self.sensors: list[object] = list(sensors) if sensors is not None else []
        self.sensor_count: int = (
            len(self.sensors) if sensor_count is None else int(sensor_count)
        )
        if sensors is not None and sensor_count is not None and sensor_count != len(self.sensors):
            raise ValueError("sensor_count must equal the number of sensors")
        self.inertia = None if inertia is None else np.asarray(inertia, dtype=np.float64)
        self.kinds: list[int] = [EST_NONE]
        self.quaternions: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0])]
        self.rates: list[np.ndarray] = [np.zeros(3)]
        self.covariances: list[np.ndarray] = [np.zeros((6, 6))]
        self.psds: list[np.ndarray] = [np.zeros((3, 3))]
        self.ukf_params: list[np.ndarray] = [_ukf_param_row(None)]
        self.weights: list[np.ndarray] = [
            _entry_determination_weights(None, self.sensor_count)
        ]
        self.objects: list[AttitudeEstimator | None] = [None]
        empty = prepare_augmented_estimator(None, self._sensor_list())
        self.augmented: list[tuple[np.ndarray, ...]] = [empty]
        # Row-aligned model satellites (None: the simulated satellite) and
        # the models given for estimators not registered yet.
        self.model_satellites: list[object | None] = [None]
        self._models: list[tuple[object, object | None]] = []

    def set_models(self, pairs) -> None:
        """Give estimators their model satellites before they are registered.

        ``pairs`` holds ``(estimator, model satellite or None)``; an
        estimator is matched by identity. A model must list the same sensors
        as the table (``validate_model_satellite`` checks it).
        """
        self._models = [(estimator, model) for estimator, model in pairs]

    def _model_of(self, estimator: object) -> object | None:
        for known, model in self._models:
            if known is estimator:
                return model
        return None

    def _sensor_list(self) -> list[object]:
        # Without sensor objects, placeholders stand for sensors without
        # estimated biases.
        return self.sensors if self.sensors else [None] * self.sensor_count

    def register(self, estimator: AttitudeEstimator | None) -> int:
        if estimator is None:
            return 0
        if not isinstance(estimator, AttitudeEstimator):
            raise TypeError(f"unsupported estimator: {type(estimator).__name__}")
        for idx, known in enumerate(self.objects):
            if known is estimator:
                return idx
        kind, q, w, p, psd = prepare_estimator(estimator)
        weights = _entry_determination_weights(estimator, self.sensor_count)
        # The entry's own model: its sensors name the bias blocks and its
        # inertia is the augmented filter's nominal inertia.
        model = self._model_of(estimator)
        if model is None:
            augmented = prepare_augmented_estimator(
                estimator, self._sensor_list(), self.inertia
            )
        else:
            augmented = prepare_augmented_estimator(
                estimator,
                list(model.adcs.sensors),  # type: ignore[attr-defined]
                np.asarray(model.geometry.inertia, dtype=np.float64),  # type: ignore[attr-defined]
            )
        if kind in (EST_AUGMENTED_MEKF, EST_AUGMENTED_UKF, EST_AUGMENTED_SRUKF):
            meta, bias_map = augmented[2], augmented[3]
            for other_kind, other in zip(self.kinds, self.augmented):
                if other_kind in (EST_AUGMENTED_MEKF, EST_AUGMENTED_UKF, EST_AUGMENTED_SRUKF):
                    if not (
                        np.array_equal(other[2], meta)
                        and np.array_equal(other[3], bias_map)
                    ):
                        raise ValueError(
                            "augmented estimators switched at runtime must share one "
                            "augmented layout (the same estimated blocks and sensor biases)"
                        )
        idx = len(self.kinds)
        self.kinds.append(kind)
        self.quaternions.append(np.ascontiguousarray(q))
        self.rates.append(np.ascontiguousarray(w))
        self.covariances.append(np.ascontiguousarray(p))
        self.psds.append(np.ascontiguousarray(psd))
        self.ukf_params.append(_ukf_param_row(estimator))
        self.weights.append(weights)
        self.augmented.append(augmented)
        self.objects.append(estimator)
        self.model_satellites.append(model)
        return idx

    @property
    def max_covariance_size(self) -> int:
        """Largest covariance size of the table (6 with no estimator)."""
        return max(p.shape[0] for p in self.covariances)

    @property
    def max_augmented_size(self) -> int:
        """Largest augmented state length of the table."""
        return max(a[0].size for a in self.augmented)

    def augmented_meta(self) -> np.ndarray | None:
        """The shared augmented layout ``aug_meta``, or None without augmented rows."""
        for kind, augmented in zip(self.kinds, self.augmented):
            if kind in (EST_AUGMENTED_MEKF, EST_AUGMENTED_UKF, EST_AUGMENTED_SRUKF):
                return augmented[2]
        return None

    def build_models(
        self, satellite: object, runtime: object, model_runtimes=None
    ) -> tuple:
        """One process model per table row, in row order.

        Each entry builds its own model from its estimator's propagation
        options (:func:`prepare_estimator_model`); row 0 and the entries that
        are not plain filters keep the constant-rate placeholder. The tuples
        are mutable (they remember the last inputs), so every call returns
        fresh ones. ``model_runtimes`` holds, per row, the prepared hardware
        of that row's model satellite (``None`` entries and ``None`` itself
        mean ``runtime``): the row's inertia, actuator axes and actuator
        noise then come from its own model.
        """
        models = []
        for row, obj in enumerate(self.objects):
            hardware = None if model_runtimes is None else model_runtimes[row]
            model_satellite = self.model_satellites[row]
            if hardware is None or model_satellite is None:
                models.append(prepare_estimator_model(obj, satellite, runtime))
            else:
                models.append(prepare_estimator_model(obj, model_satellite, hardware))
        return tuple(models)

    def to_runtime(
        self,
        models: tuple | None = None,
        thruster_changes=None,
        sensor_models: tuple | None = None,
        wheel_axes: np.ndarray | None = None,
        mtq_axes: np.ndarray | None = None,
    ) -> EstimatorRuntime:
        """Flatten the table.

        ``models`` is one process model per row, ``sensor_models`` one
        prepared sensor configuration per row and ``wheel_axes``/``mtq_axes``
        each row's actuator axes ``(rows, count, 3)``. The simulation loops
        pass all of them; without them the runtime only serves the switch
        logic.
        """
        n = len(self.kinds)
        p_max = self.max_covariance_size
        a_max = self.max_augmented_size
        covariances = np.zeros((n, p_max * p_max))
        p_dims = np.empty(n, dtype=np.int64)
        aug_states = np.zeros((n, a_max))
        aug_psds = np.zeros((n, a_max))
        aug_lens = np.empty(n, dtype=np.int64)
        aug_metas = np.empty((n, 8), dtype=np.int64)
        bias_maps = np.empty((n, self.sensor_count, 2), dtype=np.int64)
        nom_inertias = np.empty((n, 3, 3))
        for e in range(n):
            dim = self.covariances[e].shape[0]
            covariances[e, : dim * dim] = self.covariances[e].ravel()
            p_dims[e] = dim
            state, psd, meta, bias_map, nominal = self.augmented[e]
            aug_states[e, : state.size] = state
            aug_psds[e, : psd.size] = psd
            aug_lens[e] = state.size
            aug_metas[e] = meta
            bias_maps[e] = np.asarray(bias_map, dtype=np.int64).reshape(self.sensor_count, 2)
            nom_inertias[e] = nominal
        return EstimatorRuntime(
            kinds=np.asarray(self.kinds, dtype=np.int64),
            quaternions=np.ascontiguousarray(np.vstack(self.quaternions)),
            rates=np.ascontiguousarray(np.vstack(self.rates)),
            covariances=covariances,
            p_dims=p_dims,
            psds=np.ascontiguousarray(np.stack(self.psds)),
            ukf_params=np.ascontiguousarray(np.vstack(self.ukf_params)),
            weights=np.ascontiguousarray(np.vstack(self.weights)),
            aug_states=aug_states,
            aug_lens=aug_lens,
            aug_psds=aug_psds,
            aug_metas=aug_metas,
            bias_maps=bias_maps,
            nom_inertias=nom_inertias,
            thruster_changes=np.empty((0, 0)) if thruster_changes is None else thruster_changes,
            models=(
                tuple(models)
                if models is not None
                else tuple(constant_rate_model() for _ in self.kinds)
            ),
            sensor_models=() if sensor_models is None else tuple(sensor_models),
            wheel_axes=(
                np.zeros((n, 0, 3))
                if wheel_axes is None
                else np.ascontiguousarray(wheel_axes, dtype=np.float64)
            ),
            mtq_axes=(
                np.zeros((n, 0, 3))
                if mtq_axes is None
                else np.ascontiguousarray(mtq_axes, dtype=np.float64)
            ),
        )

    def allocate_live(self, wheel_count: int = 0) -> EstimatorLive:
        """Live state buffers for the largest row (loaded by the first switch)."""
        p_max = self.max_covariance_size
        # Custom estimators belong to the subsystem. Modes may inherit it
        # or select built-in filters via the existing handoff mechanism.
        custom = next(
            (obj for obj in self.objects if isinstance(obj, CustomEstimator)), None
        )
        return EstimatorLive(
            q=np.array([1.0, 0.0, 0.0, 0.0]),
            w=np.zeros(3),
            p=np.zeros(p_max * p_max),
            srukf_factor=np.zeros(p_max * p_max if EST_AUGMENTED_SRUKF in self.kinds else 0),
            aug=np.zeros(self.max_augmented_size),
            psd=np.zeros((3, 3)),
            mem=np.zeros(REQUEST_MEMORY_SIZE),
            previous_wheel_momenta=np.zeros(
                wheel_count if self.augmented_meta() is not None else 0
            ),
            skipped=np.zeros(self.sensor_count),
            custom=prepare_custom_estimator(custom),
        )

    def record_layout(self) -> tuple[int, int]:
        """``(cov_start, cov_width)`` of ``estimated_covariance`` in a recorded row.

        A table whose estimators are all six-state keeps the 6x6 covariance in
        columns 7:43. Otherwise the covariance follows the augmented state at
        ``96 + max_augmented_size`` with ``max_covariance_size**2`` columns;
        a smaller covariance fills the first ``n**2`` (row-major) and leaves
        NaN after them.
        """
        p_max = self.max_covariance_size
        if p_max == 6:
            return log_fields.SMALL_COV_START, 36
        return log_fields.AUGMENTED_START + self.max_augmented_size, p_max * p_max


def build_estimator_table(
    adcs, inertia: np.ndarray | None = None, models=None
) -> tuple[EstimatorTable, int]:
    """Table of the subsystem estimator and every mode estimator of ``adcs``.

    Returns ``(table, index of the subsystem estimator)``. Mode estimators are
    registered in mode order, as ``prepare_adcs_sm`` does. ``models`` holds
    ``(estimator, model satellite or None)`` pairs: the hardware each
    estimator assumes (``resolve_estimator_models``).
    """
    table = EstimatorTable(sensors=tuple(adcs.sensors), inertia=inertia)
    if models is not None:
        table.set_models(models)
    inherit = table.register(adcs.estimator)
    machine = getattr(adcs, "state_machine", None)
    if machine is not None:
        for mode in machine.modes:
            if mode.estimator is not None and isinstance(mode.estimator, AttitudeEstimator):
                table.register(mode.estimator)
    return table, inherit


# The first three entries belong to switch_estimator. The failure latch is
# independent of the current row, so a switch alone cannot erase a fault.
HOLD_TICKS = 3  # -1 means stop on irrecoverable failure
ACQUIRED = 4
FAULT_AGE = 5  # zero when clear, one on the first failed ADCS update
TERMINAL = 6  # failed estimator row, or 0 (reserved for EST_NONE) when clear
UNAVAILABLE = 7
GYRO_VALID = 8  # a fresh body-rate observation on the last determination tick
PREDICTION_GAP = 9  # skipped sensor periods, -1 if the input history was lost
ATTITUDE_STARTED = 10  # run-wide, including across mode switches
ZERO_COMMAND = -1
HOLD_COMMAND = -2


def new_estimator_work(obc: "OBCSubsystem | None" = None) -> np.ndarray:
    """Prepare switch bookkeeping, recovery policy and per-satellite health."""
    hold = -1 if obc is None or obc.estimator_failure == "raise" else obc.estimator_hold_ticks
    return np.array([-1, -1, 0, hold, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)


@njit(cache=True, nogil=True)
def live_covariance(est_rt: EstimatorRuntime, live: EstimatorLive, idx: int) -> np.ndarray:
    """A contiguous ``n x n`` copy of the live covariance of table row ``idx``."""
    n = est_rt.p_dims[idx]
    return live.p[: n * n].copy().reshape((n, n))


@njit(cache=True, nogil=True)
def live_augmented(est_rt: EstimatorRuntime, live: EstimatorLive, idx: int) -> np.ndarray:
    """A copy of the live augmented state of table row ``idx``."""
    return live.aug[: est_rt.aug_lens[idx]].copy()


@njit(cache=True, nogil=True)
def loaded_estimator_kind(est_rt: EstimatorRuntime, work: np.ndarray) -> int:
    """Read the current estimator even on a tick with no scheduled update."""
    idx = work[0]
    return int(est_rt.kinds[idx]) if idx >= 0 else EST_NONE


@njit(cache=True, nogil=True)
def live_trace(est_rt: EstimatorRuntime, live: EstimatorLive, est_work: np.ndarray) -> float:
    """Trace of the live covariance, NaN with no estimator loaded."""
    idx = est_work[0]
    if idx < 0 or est_rt.kinds[idx] == EST_NONE:
        return np.nan
    n = est_rt.p_dims[idx]
    total = 0.0
    for i in range(n):
        total += live.p[i * n + i]
    return total


@njit(cache=True, nogil=True)
def switch_estimator(
    est_idx: int,
    mode: int,
    reset: bool,
    est_work: np.ndarray,
    est_rt: EstimatorRuntime,
    live: EstimatorLive,
) -> int:
    """Make table row ``est_idx`` the live estimator and return its kind.

    The first three entries of ``est_work`` track the loaded row, previous
    mode and whether a prior has ever been loaded. The remaining entries hold
    the fault policy and health (see :func:`new_estimator_work`).
    Nothing happens while the row stays the same, unless ``mode`` changed
    and ``reset`` is set. On the first load or a reset the new row starts
    from its prior (quaternion, rate, covariance, augmented state).
    Otherwise the live estimate of the previous row is carried into the
    prior through named blocks (:func:`carry_estimate_arrays`): blocks both
    share carry with their cross-covariance, blocks only the new row has
    keep its prior, the rest are dropped, and the EKF's quaternion
    covariance converts at the mean. A block whose covariance is not finite
    (a QUEST or TRIAD attitude without a solution) keeps the prior
    covariance, and so does the rate block when leaving QUEST or TRIAD,
    which know no rate covariance.

    A row without an estimator holds the live attitude and rate. The next
    estimator starts from them with its prior covariance, and so does a
    QUEST, TRIAD or REQUEST row, which writes its own attitude covariance
    each tick. REQUEST counts as QUEST on leaving it, and its memory starts
    empty whenever its row is loaded.
    """
    previous = est_work[0]
    mode_changed = mode != est_work[1]
    est_work[1] = mode
    if est_idx == previous and not (mode_changed and reset):
        return est_rt.kinds[est_idx]
    # Preserve rate availability across an intervening mode without a filter.
    carry_rate = previous >= 0 and (
        est_rt.kinds[previous] not in (EST_QUEST, EST_TRIAD, EST_REQUEST, EST_NONE)
        or est_work[GYRO_VALID] != 0
    )
    est_work[GYRO_VALID] = 0
    est_work[ACQUIRED] = 0
    kind = est_rt.kinds[est_idx]
    if kind == EST_NONE:
        est_work[GYRO_VALID] = carry_rate
        if est_work[PREDICTION_GAP]:
            # Do not hand a stale mean to a later estimator.
            est_work[2] = 0
            est_work[PREDICTION_GAP] = 0
        est_work[0] = est_idx
        return kind
    # The same estimator can be bound to several modes. A gap without
    # estimation does not authorize a retry of a terminally failed row.
    if est_work[TERMINAL] == est_idx and not reset:
        est_work[0] = est_idx
        return kind
    est_work[TERMINAL] = 0
    keep = not reset and est_work[2] != 0 and est_work[FAULT_AGE] == 0
    if not keep:
        est_work[PREDICTION_GAP] = 0
    held = keep and (
        previous < 0
        or est_rt.kinds[previous] == EST_NONE
        or kind == EST_QUEST
        or kind == EST_TRIAD
        or kind == EST_REQUEST
    )
    carry = keep and not held
    # The new row's prior, then the carried estimate on top of it.
    n = est_rt.p_dims[est_idx]
    a_len = est_rt.aug_lens[est_idx]
    q = est_rt.quaternions[est_idx].copy()
    w = est_rt.rates[est_idx].copy()
    p = est_rt.covariances[est_idx, : n * n].copy().reshape((n, n))
    aug = est_rt.aug_states[est_idx, :a_len].copy()
    if held:
        if kind == EST_EKF:
            recenter_ekf_covariance(p, q, live.q)
        q[:] = live.q
        if carry_rate:
            w[:] = live.w
    if carry:
        n_src = est_rt.p_dims[previous]
        a_src = est_rt.aug_lens[previous]
        src_q = live.q.copy()
        src_w = live.w.copy() if carry_rate else w.copy()
        src_p = live.p[: n_src * n_src].copy().reshape((n_src, n_src))
        src_aug = live.aug[:a_src].copy()
        if (
            est_rt.kinds[previous] == EST_QUEST
            or est_rt.kinds[previous] == EST_TRIAD
            or est_rt.kinds[previous] == EST_REQUEST
        ):
            src_p[3:6, :] = np.nan
            src_p[:, 3:6] = np.nan
        carry_estimate_arrays(
            est_rt.kinds[previous] == EST_EKF,
            src_q,
            src_w,
            src_aug,
            src_p,
            est_rt.aug_metas[previous],
            est_rt.bias_maps[previous],
            kind == EST_EKF,
            q,
            w,
            aug,
            p,
            est_rt.aug_metas[est_idx],
            est_rt.bias_maps[est_idx],
        )
    live.q[:] = q
    live.w[:] = w
    live.srukf_factor[:] = 0.0
    live.p[:] = 0.0
    live.p[: n * n] = p.ravel()
    live.aug[:] = 0.0
    live.aug[:a_len] = aug
    live.psd[:, :] = est_rt.psds[est_idx]
    if kind == CUSTOM_ESTIMATOR:
        # Private filter memory does not carry across estimator handoffs.
        live.custom.state[:] = 0.0
    # A REQUEST memory starts empty whenever a row is loaded.
    live.mem[:] = 0.0
    # The row's process model starts without remembered inputs whenever it is
    # loaded: its first prediction then uses the current inputs at both ends.
    est_rt.models[est_idx][14][:] = 0.0
    est_work[0] = est_idx
    est_work[2] = 1
    return kind


def prepare_augmented_estimator(
    estimator: AttitudeEstimator | None,
    sensors: tuple[object, ...] | list[object] | None = None,
    satellite_inertia: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(
        estimator,
        (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
    ):
        if satellite_inertia is not None:
            satellite_inertia = symmetric_geometry_inertia(satellite_inertia)
        return estimator.build_augmented_config(sensors, satellite_inertia)
    return (
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(8, dtype=np.int64),
        np.full((len(sensors) if sensors is not None else 0, 2), -1, dtype=np.int64),
        np.eye(3, dtype=np.float64),
    )


def prepare_ukf_params(estimator: AttitudeEstimator | None) -> np.ndarray:
    """Return the compiled loops' UKF parameters for the attached path.

    Trims :func:`_ukf_param_row` to the width each loop reads. The sequential
    UKF and SRUKF keep their two fine-sensor switches: a fourth entry, 1.0
    when ``fine_sensor_underweighting`` is on and 0.0 when it is off, and a
    fifth, 1.0 when ``fine_sensor_no_reading_update`` is on and 0.0 when it
    is off. The augmented UKF and SRUKF keep ``[alpha, beta, kappa]`` and
    their underweighting switch. The batched filter and the no-estimator
    default keep ``[alpha, beta, kappa]``. An ``AttitudeREQUEST`` gets ``[rho, 0, 0,
    0]`` followed by its empty memory, which the loops without an estimator
    table update in place.
    """
    row = _ukf_param_row(estimator)
    if isinstance(estimator, AttitudeREQUEST):
        params = np.zeros(4 + REQUEST_MEMORY_SIZE)
        params[:4] = row[:4]
        return params
    if isinstance(estimator, (AttitudeSequentialUKF, AttitudeSequentialSRUKF)):
        return row
    if isinstance(estimator, (AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)):
        return row[:4].copy()
    return row[:3].copy()


# Inline inside the diagnostics branch so Numba can discard the filter's
# diagnostic call when a caller omits the optional arrays.
@njit(inline="always")
def _validate_diagnostics(truth_q, truth_w, diagnostics) -> None:
    """Raise when a diagnostic update lacks the truth state or storage."""
    if truth_q is None or truth_w is None or diagnostics is None:
        raise ValueError("diagnostic updates require truth state and storage")


@njit(cache=True, nogil=True)
def _sigma_point_weights(
    ukf_params: np.ndarray | None, kappa_default: float
) -> tuple[float, float, float]:
    """``(alpha, beta, kappa)``, the standard defaults without parameters."""
    if ukf_params is None:
        return 1.0, 2.0, kappa_default
    return ukf_params[0], ukf_params[1], ukf_params[2]


@njit(cache=True, nogil=True)
def _fine_sensor_options(
    ukf_params: np.ndarray | None, references: np.ndarray | None
) -> tuple[bool, bool, bool]:
    """``(underweighting, no_reading, sun_lit)`` of the sequential filters.

    The no-reading update needs the estimator switch and a lit Sun (row 3 of
    the references from ``attitude_references()``).
    """
    underweighting = ukf_params is not None and ukf_params.size > 3 and ukf_params[3] != 0.0
    no_reading = ukf_params is not None and ukf_params.size > 4 and ukf_params[4] != 0.0
    sun_lit = (
        references is not None
        and references.shape[0] > 3
        and references[3, 0] > 0.0
    )
    return underweighting, no_reading, sun_lit


@njit(cache=True, nogil=True)
def _store_step_result(q, w, covariance, q_new, w_new, p_new) -> None:
    """Write a filter step's fresh arrays into the live buffers."""
    q[:] = q_new
    w[:] = w_new
    covariance[:, :] = p_new


@njit(cache=True, nogil=True)
def _record_determination_diagnostics(
    flags: int, covariance: np.ndarray, diagnostics: np.ndarray | None
) -> None:
    """The attitude and rate blocks, as the filters record them."""
    if diagnostics is not None:
        if flags & log_fields.LOG_ATTITUDE_COV:
            diagnostics[log_fields.DIAG_ATTITUDE_COV] = covariance[:3, :3].ravel()
        if flags & log_fields.LOG_RATE_COV:
            diagnostics[log_fields.DIAG_RATE_COV] = covariance[3:6, 3:6].ravel()


@njit(cache=True, nogil=True)
def update_estimator(
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int = 0,
    truth_q: np.ndarray | None = None,
    truth_w: np.ndarray | None = None,
    diagnostics: np.ndarray | None = None,
    references: np.ndarray | None = None,
    ukf_params: np.ndarray | None = None,
    custom: CustomEstimatorRuntime | None = None,
    time_s: float = 0.0,
    weights: np.ndarray | None = None,
    memory: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> None:
    if kind == CUSTOM_ESTIMATOR:
        if custom is None or references is None or diagnostics is None:
            raise ValueError("CustomEstimator requires a prepared sensor update")
        step_custom_estimator(
            custom, time_s, dt, readings, sensor_config, references,
            q, w, covariance, flags, diagnostics,
        )
    elif kind == EST_MEKF:
        if flags & DIAGNOSTICS_MASK:
            _validate_diagnostics(truth_q, truth_w, diagnostics)
            q_new, w_new, p_new = step_with_diagnostics(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics,
                references,
                model,
                inputs,
                skipped,
            )
        else:
            q_new, w_new, p_new = mekf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                references=references,
                model=model,
                inputs=inputs,
                skipped=skipped,
            )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    elif kind == EST_EKF:
        if flags & DIAGNOSTICS_MASK:
            _validate_diagnostics(truth_q, truth_w, diagnostics)
            q_new, w_new, p_new = ekf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics,
                references,
                model,
                inputs,
                skipped,
            )
        else:
            q_new, w_new, p_new = ekf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                references=references,
                model=model,
                inputs=inputs,
                skipped=skipped,
            )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    elif kind == EST_UKF:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        if flags & DIAGNOSTICS_MASK:
            _validate_diagnostics(truth_q, truth_w, diagnostics)
            q_new, w_new, p_new = ukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics,
                references,
                alpha,
                beta,
                kappa,
                underweighting,
                no_reading,
                sun_lit,
                model,
                inputs,
                skipped,
            )
        else:
            q_new, w_new, p_new = ukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                references=references,
                alpha=alpha,
                beta=beta,
                kappa=kappa,
                fine_sensor_underweighting=underweighting,
                no_reading_update=no_reading,
                sun_lit=sun_lit,
                model=model,
                inputs=inputs,
                skipped=skipped,
            )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    elif kind == EST_SRUKF:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        if flags & DIAGNOSTICS_MASK:
            _validate_diagnostics(truth_q, truth_w, diagnostics)
            q_new, w_new, p_new = srukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics,
                references,
                alpha,
                beta,
                kappa,
                underweighting,
                no_reading,
                sun_lit,
                model,
                inputs,
                skipped,
            )
        else:
            q_new, w_new, p_new = srukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                references=references,
                alpha=alpha,
                beta=beta,
                kappa=kappa,
                fine_sensor_underweighting=underweighting,
                no_reading_update=no_reading,
                sun_lit=sun_lit,
                model=model,
                inputs=inputs,
                skipped=skipped,
            )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    elif kind == EST_BATCHED_UKF:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        if flags & DIAGNOSTICS_MASK:
            _validate_diagnostics(truth_q, truth_w, diagnostics)
            q_new, w_new, p_new = batched_ukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics,
                references,
                alpha,
                beta,
                kappa,
                model,
                inputs,
                skipped,
            )
        else:
            q_new, w_new, p_new = batched_ukf_step(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                references=references,
                alpha=alpha,
                beta=beta,
                kappa=kappa,
                model=model,
                inputs=inputs,
                skipped=skipped,
            )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    elif kind == EST_QUEST or kind == EST_TRIAD:
        # Non-recursive: re-resolve attitude from this tick's directions and
        # hold the previous estimate when a determination is not available.
        # The step also writes the attitude covariance (NaN without a
        # solution) into the top-left block of ``covariance``.
        if references is None:
            return
        if weights is None:
            weights = np.ones(0)
        q_new, w_new, p_new = step_determination(
            kind, q, w, covariance, readings, sensor_config, references, weights
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
        _record_determination_diagnostics(flags, covariance, diagnostics)
    elif kind == EST_REQUEST:
        # Recursive QUEST: ``ukf_params[0]`` is rho. The memory is ``memory``
        # or, without it, the tail of ``ukf_params``; it is updated in place.
        if references is None:
            return
        if ukf_params is None:
            raise ValueError("REQUEST needs its parameters")
        if weights is None:
            weights = np.ones(0)
        if memory is not None:
            request_memory = memory
        else:
            if ukf_params.size < 4 + REQUEST_MEMORY_SIZE:
                raise ValueError("REQUEST needs its memory")
            request_memory = ukf_params[4 : 4 + REQUEST_MEMORY_SIZE]
        q_new, w_new, p_new = step_request(
            q,
            w,
            covariance,
            request_memory,
            ukf_params[0],
            dt,
            readings,
            sensor_config,
            references,
            weights,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
        _record_determination_diagnostics(flags, covariance, diagnostics)
    else:
        raise ValueError("unsupported estimator kind")


@njit(cache=True, nogil=True)
def update_augmented_estimator(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None = None,
    estimator_kind: int = EST_AUGMENTED_MEKF,
    ukf_params: np.ndarray | None = None,
    flags: int = 0,
    diagnostics: np.ndarray | None = None,
    skipped: np.ndarray | None = None,
    srukf_factor: np.ndarray | None = None,
) -> None:
    if estimator_kind == EST_AUGMENTED_UKF or estimator_kind == EST_AUGMENTED_SRUKF:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 3.0 - covariance.shape[0])
        underweighting = ukf_params is not None and ukf_params.size > 3 and ukf_params[3] != 0.0
        args = (
            q,
            w,
            aug_state,
            covariance,
            acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            dt,
            readings,
            sensor_config,
            references,
            alpha,
            beta,
            kappa,
            underweighting,
            flags,
            diagnostics,
            skipped,
        )
        if estimator_kind == EST_AUGMENTED_UKF:
            q_new, w_new, aug_new, p_new = _step_augmented_ukf(*args)
        else:
            q_new, w_new, aug_new, p_new = _step_augmented_srukf(*(args + (srukf_factor,)))
    else:  # EST_AUGMENTED_MEKF
        q_new, w_new, aug_new, p_new = _step_augmented(
            q,
            w,
            aug_state,
            covariance,
            acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            dt,
            readings,
            sensor_config,
            references,
            flags,
            diagnostics,
            skipped,
        )
    aug_state[:] = aug_new
    _store_step_result(q, w, covariance, q_new, w_new, p_new)


# ---------------------------------------------------------------------------
# Per-estimator leaf kernels & Python dispatchers (compile only active kind)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _predict_mekf_span(q, w, cov, psd, span, model, inputs) -> bool:
    try:
        q[:], w[:], cov[:, :] = predict_mekf(q, w, cov, psd, span, model, inputs)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _predict_ekf_span(q, w, cov, psd, span, model, inputs) -> bool:
    try:
        q[:], w[:], cov[:, :] = predict_ekf(q, w, cov, psd, span, model, inputs)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _predict_srukf_span(q, w, cov, psd, span, model, inputs, alpha, beta, kappa) -> bool:
    try:
        q[:], w[:], cov[:, :] = predict_srukf(
            q, w, cov, psd, span, model, inputs, alpha, beta, kappa
        )
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _predict_ukf_span(q, w, cov, psd, span, model, inputs, alpha, beta, kappa) -> bool:
    try:
        q[:], w[:], cov[:, :] = predict_ukf(
            q, w, cov, psd, span, model, inputs, alpha, beta, kappa
        )
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _prep_aug_wheel_impulse(inputs, dt, y, meta, previous) -> None:
    if meta[1] or meta[3] or meta[5]:
        for i in range(previous.size):
            momentum = y[runtime_codes.BASE_SIZE + i]
            if dt > 0.0:
                inputs[0][i] = (previous[i] - momentum) / dt
                inputs[1][i] = previous[i]
            previous[i] = momentum


@njit(cache=True, nogil=True)
def _predict_aug_mekf_span(q, w, cov, psd, model, inputs, dt, y, augmented) -> bool:
    state, aug_psd, meta, previous, _factor = augmented
    try:
        _prep_aug_wheel_impulse(inputs, dt, y, meta, previous)
        if dt <= 0.0:
            return True
        q1, w1, state1, p1 = predict_augmented_mekf(
            q, w, state, cov, psd, aug_psd, meta, model, inputs, dt
        )
        q[:] = q1
        w[:] = w1
        state[:] = state1
        cov[:, :] = p1
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _predict_aug_ukf_span(q, w, cov, psd, params, model, inputs, dt, y, augmented) -> bool:
    state, aug_psd, meta, previous, _factor = augmented
    try:
        _prep_aug_wheel_impulse(inputs, dt, y, meta, previous)
        if dt <= 0.0:
            return True
        unused = np.zeros(3)
        q1, w1, state1, p1 = predict_augmented_ukf(
            q, w, state, cov, psd, aug_psd, meta, model[1], unused, unused, unused,
            dt, params[0], params[1], params[2], (model, inputs),
        )
        q[:] = q1
        w[:] = w1
        state[:] = state1
        cov[:, :] = p1
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _predict_aug_srukf_span(q, w, cov, psd, params, model, inputs, dt, y, augmented) -> bool:
    state, aug_psd, meta, previous, factor = augmented
    try:
        _prep_aug_wheel_impulse(inputs, dt, y, meta, previous)
        if dt <= 0.0:
            return True
        unused = np.zeros(3)
        q1, w1, state1, lower = predict_sqrt_augmented(
            q, w, state, load_srukf_factor(cov, factor), psd, aug_psd, meta, model[1],
            unused, unused, unused, dt, params[0], params[1], params[2], (model, inputs),
        )
        p1 = store_srukf_factor(lower, factor)
        q[:] = q1
        w[:] = w1
        state[:] = state1
        cov[:, :] = p1
    except NUMERICAL_FAILURE:
        return False
    return True


def _predict_span_py(kind, q, w, cov, psd, params, model, inputs, span, y, augmented) -> bool:
    if augmented is not None:
        if kind == EST_AUGMENTED_MEKF:
            return _predict_aug_mekf_span(q, w, cov, psd, model, inputs, span, y, augmented)
        if kind == EST_AUGMENTED_SRUKF:
            return _predict_aug_srukf_span(
                q, w, cov, psd, params, model, inputs, span, y, augmented
            )
        return _predict_aug_ukf_span(q, w, cov, psd, params, model, inputs, span, y, augmented)
    if kind == EST_MEKF:
        return _predict_mekf_span(q, w, cov, psd, span, model, inputs)
    if kind == EST_EKF:
        return _predict_ekf_span(q, w, cov, psd, span, model, inputs)
    if kind == EST_SRUKF:
        return _predict_srukf_span(
            q, w, cov, psd, span, model, inputs, params[0], params[1], params[2]
        )
    return _predict_ukf_span(
        q, w, cov, psd, span, model, inputs, params[0], params[1], params[2]
    )


def estimator_inputs_py(
    model: tuple[np.ndarray, ...],
    y: np.ndarray,
    jd: float,
    p: "RuntimeParameters",
    enabled: np.ndarray,
    orbit_state: np.ndarray | None = None,
) -> _ProcessInputs:
    """Python counterpart of ``estimator_inputs`` compiling only enabled env models."""
    if model[0][0] != 1:
        empty = np.zeros(0)
        return (empty, empty, empty, empty)
    flags = int(model[0][1])
    orbit = y[runtime_codes.ORBIT] if orbit_state is None else orbit_state
    position = orbit[:3]
    environment = np.zeros(ENVIRONMENT_SIZE)
    environment[0:3] = position
    environment[3:6] = orbit[3:6]
    if flags & DRAG:
        environment[3:6] = orbit[3:6] - co_rotating_atmosphere_velocity(position, jd)
        if p.atmosphere_kind == ATMOSPHERE_SMAD:
            environment[12] = smad_density(
                position, jd, p.atmosphere_altitude_km, p.atmosphere_log_density
            )
        else:
            f107, f107a, ap = space_weather_indices(
                jd, p.sw_start_jd, p.sw_f107, p.sw_f107a, p.sw_ap, p.sw_pinned, p.sw_fallback
            )
            environment[12] = nrlmsise00_density(position, jd, f107, f107a, ap)
    if flags & SRP:
        sun = 1000.0 * ephemeris_position(
            BODY_SUN, utc_jd_to_tdb_jd(jd), p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
        )
        environment[9:12] = sun
        illumination, _, _ = eclipse_state(position, sun, p.radius, SUN_RADIUS_M)
        environment[13] = illumination
    environment[6:9] = np.nan
    if p.mtq_axes.shape[0] > 0 or (flags & RESIDUAL_DIPOLE):
        if p.magnetic_kind == MAGNETIC_IGRF14:
            environment[6:9] = igrf14_field_inertial_tesla(
                position, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_WMM:
            environment[6:9] = wmm_field_inertial_tesla(
                position, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_CHAOS8:
            environment[6:9] = chaos8_field_inertial_tesla(
                position,
                jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
    if flags & THRUSTER:
        for i in range(p.thruster_enabled.size):
            if enabled[i]:
                environment[14:17] += model[15][i]
    n_w = p.requested_wheel.size
    commands = np.empty(n_w + p.requested_dipole.size)
    commands[:n_w] = p.requested_wheel
    commands[n_w:] = p.requested_dipole
    return advance_inputs(
        model,
        environment,
        commands,
        y[runtime_codes.BASE_SIZE : runtime_codes.BASE_SIZE + n_w].copy(),
    )


def prediction_interval_py(
    history: np.ndarray,
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    cov: np.ndarray,
    psd: np.ndarray,
    params: np.ndarray,
    model: tuple[np.ndarray, ...],
    y: np.ndarray,
    now: float,
    jd: float,
    dt: float,
    runtime: "RuntimeParameters",
    augmented: _AugmentedSpan | None = None,
    orbit_state: np.ndarray | None = None,
    measured_wheels: bool = False,
) -> tuple[float, _ProcessInputs, bool]:
    """Python counterpart of ``prediction_interval`` compiling only the active estimator."""
    count = int(history[0, 0]) if history.size else 0
    if not count and (augmented is None or model[0][0] == 0):
        inputs = estimator_inputs_py(model, y, jd, runtime, runtime.thruster_enabled, orbit_state)
        return dt, inputs, True
    start = now - dt
    wheel_start = 2 + runtime.thruster_enabled.size
    c = wheel_start + runtime.requested_wheel.size + runtime.requested_dipole.size
    for i in range(1, count + 1):
        row = history[i]
        end = row[0]
        last = bool(time_reached(end, now))
        inputs = estimator_inputs_py(
            model,
            row[c:],
            jd - (now - end) / 86400.0,
            runtime,
            row[2:wheel_start],
            orbit_state if last else None,
        )
        inputs[0][:] = row[wheel_start:c]
        span = (now if last else end) - start
        if last and augmented is None:
            return span, inputs, True
        rate = w.copy()
        ok = _predict_span_py(kind, q, w, cov, psd, params, model, inputs, span, row[c:], augmented)
        if not ok or last:
            return 0.0, inputs, ok
        if measured_wheels:
            carry_momentum(model, inputs, span, w - rate)
        start = end
    inputs = estimator_inputs_py(model, y, jd, runtime, runtime.thruster_enabled, orbit_state)
    span = dt if count == 0 else now - start
    if augmented is not None:
        ok = _predict_span_py(kind, q, w, cov, psd, params, model, inputs, span, y, augmented)
        return 0.0, inputs, ok
    return span, inputs, True


@njit(cache=True, nogil=True)
def _update_mekf_plain(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
    references, model, inputs, skipped,
) -> bool:
    try:
        q_new, w_new, p_new = mekf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            references=references, model=model, inputs=inputs, skipped=skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_mekf_diag(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config, flags,
    truth_q, truth_w, diagnostics, references, model, inputs, skipped,
) -> bool:
    try:
        _validate_diagnostics(truth_q, truth_w, diagnostics)
        q_new, w_new, p_new = step_with_diagnostics(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            flags, truth_q, truth_w, diagnostics, references, model, inputs, skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_ekf_plain(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
    references, model, inputs, skipped,
) -> bool:
    try:
        q_new, w_new, p_new = ekf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            references=references, model=model, inputs=inputs, skipped=skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_ekf_diag(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config, flags,
    truth_q, truth_w, diagnostics, references, model, inputs, skipped,
) -> bool:
    try:
        _validate_diagnostics(truth_q, truth_w, diagnostics)
        q_new, w_new, p_new = ekf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            flags, truth_q, truth_w, diagnostics, references, model, inputs, skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_ukf_plain(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
    references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        q_new, w_new, p_new = ukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            references=references, alpha=alpha, beta=beta, kappa=kappa,
            fine_sensor_underweighting=underweighting, no_reading_update=no_reading,
            sun_lit=sun_lit, model=model, inputs=inputs, skipped=skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_ukf_diag(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config, flags,
    truth_q, truth_w, diagnostics, references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        _validate_diagnostics(truth_q, truth_w, diagnostics)
        q_new, w_new, p_new = ukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
            underweighting, no_reading, sun_lit, model, inputs, skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_srukf_plain(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
    references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        q_new, w_new, p_new = srukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            references=references, alpha=alpha, beta=beta, kappa=kappa,
            fine_sensor_underweighting=underweighting, no_reading_update=no_reading,
            sun_lit=sun_lit, model=model, inputs=inputs, skipped=skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_srukf_diag(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config, flags,
    truth_q, truth_w, diagnostics, references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
        _validate_diagnostics(truth_q, truth_w, diagnostics)
        q_new, w_new, p_new = srukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
            underweighting, no_reading, sun_lit, model, inputs, skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_batched_ukf_plain(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
    references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        q_new, w_new, p_new = batched_ukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            references=references, alpha=alpha, beta=beta, kappa=kappa,
            model=model, inputs=inputs, skipped=skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_batched_ukf_diag(
    q, w, covariance, acceleration_psd, dt, readings, sensor_config, flags,
    truth_q, truth_w, diagnostics, references, ukf_params, model, inputs, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
        _validate_diagnostics(truth_q, truth_w, diagnostics)
        q_new, w_new, p_new = batched_ukf_step(
            q, w, covariance, acceleration_psd, dt, readings, sensor_config,
            flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
            model, inputs, skipped,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_determination(
    kind, q, w, covariance, readings, sensor_config, references, weights, flags, diagnostics
) -> bool:
    try:
        if references is None:
            return True
        if weights is None:
            weights = np.ones(0)
        q_new, w_new, p_new = step_determination(
            kind, q, w, covariance, readings, sensor_config, references, weights
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
        _record_determination_diagnostics(flags, covariance, diagnostics)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_request(
    q, w, covariance, memory, ukf_params, dt, readings, sensor_config, references, weights, flags, diagnostics
) -> bool:
    try:
        if references is None:
            return True
        if ukf_params is None:
            raise ValueError("REQUEST needs its parameters")
        if weights is None:
            weights = np.ones(0)
        request_memory = memory if memory is not None else ukf_params[4 : 4 + REQUEST_MEMORY_SIZE]
        q_new, w_new, p_new = step_request(
            q, w, covariance, request_memory, ukf_params[0], dt, readings,
            sensor_config, references, weights,
        )
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
        _record_determination_diagnostics(flags, covariance, diagnostics)
    except NUMERICAL_FAILURE:
        return False
    return True


def update_estimator_py(
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int = 0,
    truth_q: np.ndarray | None = None,
    truth_w: np.ndarray | None = None,
    diagnostics: np.ndarray | None = None,
    references: np.ndarray | None = None,
    ukf_params: np.ndarray | None = None,
    custom: CustomEstimatorRuntime | None = None,
    time_s: float = 0.0,
    weights: np.ndarray | None = None,
    memory: np.ndarray | None = None,
    model: tuple[np.ndarray, ...] | None = None,
    inputs: tuple[np.ndarray, ...] | None = None,
    skipped: np.ndarray | None = None,
) -> bool:
    """Python dispatcher that calls each estimator kernel directly (no wrapper compile)."""
    use_diag = bool(flags & DIAGNOSTICS_MASK)
    try:
        if kind == EST_MEKF:
            if use_diag:
                if truth_q is None or truth_w is None or diagnostics is None:
                    raise ValueError("estimator diagnostics require truth state and row buffer")
                q_new, w_new, p_new = step_with_diagnostics(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    flags, truth_q, truth_w, diagnostics, references, model, inputs, skipped,
                )
            else:
                q_new, w_new, p_new = mekf_step_py(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    references=references, model=model, inputs=inputs, skipped=skipped,
                )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            return True
        if kind == EST_EKF:
            if use_diag:
                if truth_q is None or truth_w is None or diagnostics is None:
                    raise ValueError("estimator diagnostics require truth state and row buffer")
                q_new, w_new, p_new = ekf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    flags, truth_q, truth_w, diagnostics, references, model, inputs, skipped,
                )
            else:
                q_new, w_new, p_new = ekf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    references=references, model=model, inputs=inputs, skipped=skipped,
                )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            return True
        if kind == EST_UKF:
            alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
            underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
            if use_diag:
                if truth_q is None or truth_w is None or diagnostics is None:
                    raise ValueError("estimator diagnostics require truth state and row buffer")
                q_new, w_new, p_new = ukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
                    underweighting, no_reading, sun_lit, model, inputs, skipped,
                )
            else:
                q_new, w_new, p_new = ukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    references=references, alpha=alpha, beta=beta, kappa=kappa,
                    fine_sensor_underweighting=underweighting, no_reading_update=no_reading,
                    sun_lit=sun_lit, model=model, inputs=inputs, skipped=skipped,
                )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            return True
        if kind == EST_SRUKF:
            alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
            underweighting, no_reading, sun_lit = _fine_sensor_options(ukf_params, references)
            if use_diag:
                if truth_q is None or truth_w is None or diagnostics is None:
                    raise ValueError("estimator diagnostics require truth state and row buffer")
                q_new, w_new, p_new = srukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
                    underweighting, no_reading, sun_lit, model, inputs, skipped,
                )
            else:
                q_new, w_new, p_new = srukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    references=references, alpha=alpha, beta=beta, kappa=kappa,
                    fine_sensor_underweighting=underweighting, no_reading_update=no_reading,
                    sun_lit=sun_lit, model=model, inputs=inputs, skipped=skipped,
                )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            return True
        if kind == EST_BATCHED_UKF:
            alpha, beta, kappa = _sigma_point_weights(ukf_params, 0.0)
            if use_diag:
                if truth_q is None or truth_w is None or diagnostics is None:
                    raise ValueError("estimator diagnostics require truth state and row buffer")
                q_new, w_new, p_new = batched_ukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
                    model, inputs, skipped,
                )
            else:
                q_new, w_new, p_new = batched_ukf_step(
                    q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                    references=references, alpha=alpha, beta=beta, kappa=kappa,
                    model=model, inputs=inputs, skipped=skipped,
                )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            return True
        if kind == EST_QUEST or kind == EST_TRIAD:
            if references is None:
                return True
            q_new, w_new, p_new = step_determination(
                kind, q, w, covariance, readings, sensor_config, references,
                np.ones(0) if weights is None else weights,
            )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            _record_determination_diagnostics(flags, covariance, diagnostics)
            return True
        if kind == EST_REQUEST:
            if references is None:
                return True
            if ukf_params is None:
                raise ValueError("REQUEST needs its parameters")
            request_memory = memory if memory is not None else ukf_params[4 : 4 + REQUEST_MEMORY_SIZE]
            q_new, w_new, p_new = step_request(
                q, w, covariance, request_memory, ukf_params[0], dt, readings,
                sensor_config, references, np.ones(0) if weights is None else weights,
            )
            _store_step_result(q, w, covariance, q_new, w_new, p_new)
            _record_determination_diagnostics(flags, covariance, diagnostics)
            return True
        if kind == CUSTOM_ESTIMATOR:
            if custom is None or references is None or diagnostics is None:
                raise ValueError("CustomEstimator requires a prepared sensor update")
            step_custom_estimator(
                custom, time_s, dt, readings, sensor_config, references,
                q, w, covariance, flags, diagnostics,
            )
            return True
    except NUMERICAL_FAILURE:
        return False
    raise ValueError("unsupported estimator kind")


@njit(cache=True, nogil=True)
def _update_aug_mekf(
    q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
    sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
    dt, readings, sensor_config, references, flags, diagnostics, skipped,
) -> bool:
    try:
        q_new, w_new, aug_new, p_new = _step_augmented(
            q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
            sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
            dt, readings, sensor_config, references, flags, diagnostics, skipped,
        )
        aug_state[:] = aug_new
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_aug_ukf(
    q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
    sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
    dt, readings, sensor_config, references, ukf_params, flags, diagnostics, skipped,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 3.0 - covariance.shape[0])
        underweighting = ukf_params is not None and ukf_params.size > 3 and ukf_params[3] != 0.0
        q_new, w_new, aug_new, p_new = _step_augmented_ukf(
            q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
            sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
            dt, readings, sensor_config, references, alpha, beta, kappa,
            underweighting, flags, diagnostics, skipped,
        )
        aug_state[:] = aug_new
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


@njit(cache=True, nogil=True)
def _update_aug_srukf(
    q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
    sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
    dt, readings, sensor_config, references, ukf_params, flags, diagnostics, skipped, srukf_factor,
) -> bool:
    try:
        alpha, beta, kappa = _sigma_point_weights(ukf_params, 3.0 - covariance.shape[0])
        underweighting = ukf_params is not None and ukf_params.size > 3 and ukf_params[3] != 0.0
        q_new, w_new, aug_new, p_new = _step_augmented_srukf(
            q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
            sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
            dt, readings, sensor_config, references, alpha, beta, kappa,
            underweighting, flags, diagnostics, skipped, srukf_factor,
        )
        aug_state[:] = aug_new
        _store_step_result(q, w, covariance, q_new, w_new, p_new)
    except NUMERICAL_FAILURE:
        return False
    return True


def update_augmented_estimator_py(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray | None = None,
    estimator_kind: int = EST_AUGMENTED_MEKF,
    ukf_params: np.ndarray | None = None,
    flags: int = 0,
    diagnostics: np.ndarray | None = None,
    skipped: np.ndarray | None = None,
    srukf_factor: np.ndarray | None = None,
) -> bool:
    """Python dispatcher that compiles only the selected augmented estimator kernel."""
    if estimator_kind == EST_AUGMENTED_UKF:
        return _update_aug_ukf(
            q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
            sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
            dt, readings, sensor_config, references, ukf_params, flags, diagnostics, skipped,
        )
    if estimator_kind == EST_AUGMENTED_SRUKF:
        return _update_aug_srukf(
            q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
            sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
            dt, readings, sensor_config, references, ukf_params, flags, diagnostics, skipped, srukf_factor,
        )
    return _update_aug_mekf(
        q, w, aug_state, covariance, acceleration_psd, aug_psd, aug_meta,
        sensor_bias_map, nominal_inertia, applied_torque, wheel_momentum,
        dt, readings, sensor_config, references, flags, diagnostics, skipped,
    )
