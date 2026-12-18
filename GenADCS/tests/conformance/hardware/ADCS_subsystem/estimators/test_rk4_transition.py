"""The filters' discrete transition is the derivative of their own RK4 step.

Issue #882, part 4: the EKF's transitions (central differences of the step)
and the MEKFs' ``exp(F dt)`` and Taylor series were approximations of the
step the filter takes. Each is now the exact derivative of that step,
chained through the RK4 stages, the substeps and every renormalisation:

* the MEKF and the augmented MEKF on the simulation path: ``Phi`` in the
  left error ``q_true = Exp(dtheta) q``, ``Gamma = d x+ / d commands`` and the
  parameter columns ``d x+ / d p``, of ``propagate`` with the substep count
  chosen from the prior rate;
* the EKF on the process model: ``F`` and ``Gamma`` in the raw seven-state,
  of ``propagate(q / |q|, w)`` with the substep count frozen at the prior
  rate, ``q+`` in the hemisphere of ``q``;
* the EKF at constant rate, ``q+ = normalize(Exp(-w dt) q)``;
* the standalone augmented MEKF prediction (one RK4 step).

The reference is ``_numerical_jacobian`` (Richardson-extrapolated central
differences) of the same mean each filter predicts: the backend's own
``propagate`` (whose result the predictions return bit for bit, checked
here), or the prediction itself. The configurations cover every disturbance,
wheels on and off, each augmented parameter kind, steps of 0.1 to 5 s and
1 to 23 substeps. Over them the largest difference from the reference,
over the largest entry of a block, is 1.1e-10 (the magnetorquer command
columns at 23 substeps, entries of 2e-4) and 1e-12 for ``Phi`` and
``F``. The tolerance is 1e-9 of the block plus 1e-12: the reference
rounds about 1e-16 of the propagated state over differencing steps of
about 1e-4, which is all of the 1.4e-9 relative (3e-13 absolute) seen on
the standalone prediction's inertia columns at dt = 0.1 s, whose entries
are 2e-4. The backends run the same chain and agree to 8e-16; the
tolerance is 1e-12.

Random cases keep every drag and SRP panel at least 0.05 from grazing
incidence along the whole step, and ``|w| dt / 0.1`` (the substep count)
away from integers, so the reference is smooth.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    left_attitude_jacobian,
    quaternion_multiply,
    random_quaternion,
    relative_error,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.test_dynamics_jacobians import (
    BACKENDS,
    DISTURBANCES,
    DRAG,
    GRAZING_MARGIN,
    MU,
    PARAMETERS,
    SRP,
    STANDALONE,
    Case,
    native_module,
    python_module,
    random_case,
    random_standalone,
)

TOLERANCE = 1e-9
# The reference's rounding: about 1e-16 of the propagated state (of order
# one) over differencing steps of about 1e-4.
ROUNDING = 1e-12
BACKEND_TOLERANCE = 1e-12
SEEDS = 2
# (dt in s, |w| dt in rad): the substep count is ceil(|w| dt / 0.1).
CONFIGS: dict[str, tuple[float, float]] = {
    "short": (0.1, 0.005),
    "one_second": (1.0, 0.05),
    "substeps": (2.0, 0.35),
    "fast": (1.0, 2.25),
}
# The fast cases turn the body by 2.25 rad: panels would cross grazing.
PANELS = DRAG | SRP


def _log(q: np.ndarray) -> np.ndarray:
    """Rotation vector of a unit quaternion."""
    q = q if q[0] >= 0.0 else -q
    norm = float(np.linalg.norm(q[1:]))
    if norm == 0.0:
        return np.zeros(3)
    return 2.0 * np.arctan2(norm, q[0]) * q[1:] / norm


def _conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _python_model(case: Case, control_noise: np.ndarray | None = None) -> Any:
    if control_noise is None:
        return case.python_model()
    return python_module("process_model").process_model(
        1,
        case.flags,
        case.inertia,
        case.wheel_axes,
        case.wheel_inertias,
        case.mtq_axes,
        control_noise,
        case.normals,
        case.arms,
        case.areas,
        case.drag_coefficients,
        case.optical_coefficients,
        case.dipole,
        MU,
    )


def propagate(
    backend: str,
    case: Case,
    q: np.ndarray,
    w: np.ndarray,
    state: np.ndarray,
    dt: float,
    steps: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """One backend's ``propagate`` with the parameters ``state`` (``steps`` 0: from w)."""
    if backend == "python":
        augmented = python_module("augmented_process")
        local, interval = augmented.at_parameters(
            state, case.meta, case.python_model(), case.inputs()
        )
        q_next, w_next = python_module("process_model").propagate(q, w, local, interval, dt, steps)
    else:
        q_next, w_next = native_module(backend).process_jacobians(
            "propagate", **case.native_arguments(), q=q, w=w, state=state, dt=dt, steps=steps
        )
    return np.asarray(q_next, dtype=float), np.asarray(w_next, dtype=float)


def transition(backend: str, case: Case, dt: float) -> tuple[np.ndarray, ...]:
    """``(q+, w+, Phi, Gamma, parameter columns)`` of the MEKFs' step."""
    if backend == "python":
        augmented = python_module("augmented_process")
        local, interval = augmented.at_parameters(
            case.state, case.meta, case.python_model(), case.inputs()
        )
        result = python_module("process_model").error_transition(
            case.q, case.w, local, interval, dt, case.meta, case.state.size
        )
    else:
        result = native_module(backend).process_jacobians(
            "transition", **case.native_arguments(), q=case.q, w=case.w, state=case.state, dt=dt
        )
    return tuple(np.asarray(x, dtype=float) for x in result)


def ekf_transition(backend: str, case: Case, dt: float) -> tuple[np.ndarray, ...]:
    """``(q+, w+, F, Gamma)`` of the EKF's process-model step."""
    if backend == "python":
        local, interval = python_module("augmented_process").at_parameters(
            case.state, case.meta, case.python_model(), case.inputs()
        )
        result = python_module("attitude_ekf").dynamics_transition(
            case.q, case.w, local, interval, dt
        )
    else:
        result = native_module(backend).process_jacobians(
            "ekf_transition", **case.native_arguments(), q=case.q, w=case.w, state=case.state, dt=dt
        )
    return tuple(np.asarray(x, dtype=float) for x in result)


def predict(
    backend: str,
    kind: str,
    case: Case,
    p: np.ndarray,
    dt: float,
    psd: np.ndarray,
    control_noise: np.ndarray,
    aug_psd: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """``(q+, w+, P+)`` of a filter's process-model prediction.

    ``control_noise`` is the standard deviation of each held command.
    """
    aug = np.zeros(case.state.size) if aug_psd is None else aug_psd
    if backend == "python":
        model = _python_model(case, control_noise)
        inputs = case.inputs()
        if kind == "predict_mekf":
            result = python_module("attitude_mekf").predict_dynamics(
                case.q, case.w, p, psd, dt, model, inputs
            )
        elif kind == "predict_ekf":
            result = python_module("attitude_ekf").predict_dynamics(
                case.q, case.w, p, psd, dt, model, inputs
            )
        else:
            q, w, _, covariance = python_module("augmented_process").predict_mekf(
                case.q, case.w, case.state, p, psd, aug, case.meta, model, inputs, dt
            )
            result = (q, w, covariance)
    else:
        result = native_module(backend).process_jacobians(
            kind,
            **case.native_arguments(),
            q=case.q,
            w=case.w,
            state=case.state,
            dt=dt,
            control_noise=control_noise,
            p=p,
            acceleration_psd=psd,
            aug_psd=aug,
        )
    return tuple(np.asarray(x, dtype=float) for x in result)


def _trajectory_clear(case: Case, dt: float) -> bool:
    """Every panel stays ``GRAZING_MARGIN`` from grazing over the step."""
    for k in range(17):
        q, _ = propagate("python", case, case.q, case.w, case.state, dt * k / 16)
        if not all(
            np.all(np.abs(case.normals @ direction) > GRAZING_MARGIN)
            for direction in case.directions(q)
        ):
            return False
    return True


def _rk4_case(disturbance: str, config: str, seed: int, parameters: str | None = None) -> Case:
    """A random case with ``|w| dt`` of ``config``, panels clear of grazing incidence."""
    dt, angle = CONFIGS[config]
    case = random_case(disturbance, seed, parameters)
    if config == "fast":
        case = replace(case, flags=case.flags & ~PANELS)
    rng = np.random.default_rng(1000 + seed)
    for _ in range(1000):
        w = rng.normal(size=3)
        w *= angle / dt / np.linalg.norm(w)
        candidate = replace(case, q=random_quaternion(rng), w=w)
        if not candidate.flags & PANELS or _trajectory_clear(candidate, dt):
            return candidate
    raise AssertionError("no attitude away from grazing incidence")


def _error(q_next: np.ndarray, reference: np.ndarray, w_next: np.ndarray) -> np.ndarray:
    """``[dtheta+, w+]`` of ``(q_next, w_next)`` about ``reference``."""
    return np.concatenate([_log(quaternion_multiply(q_next, _conjugate(reference))), w_next])


def _numerical_transition(backend: str, case: Case, dt: float) -> np.ndarray:
    """``[Phi, Gamma, P]`` of the MEKFs' mean, column blocks side by side."""
    q, w, state = case.q, case.w, case.state
    reference = propagate(backend, case, q, w, state, dt)[0]

    def error(c: Case, x_q: np.ndarray, x_w: np.ndarray, x_s: np.ndarray) -> np.ndarray:
        q_next, w_next = propagate(backend, c, x_q, x_w, x_s, dt)
        return _error(q_next, reference, w_next)

    # numdifftools also tries large steps, which can overflow; it discards them.
    with np.errstate(over="ignore", invalid="ignore"):
        columns = [
            left_attitude_jacobian(lambda x: error(case, x, w, state), q),
            jacobian(lambda x: error(case, q, x, state), w),
        ]
        if case.commands.size:
            columns.append(
                jacobian(lambda x: error(replace(case, commands=x), q, w, state), case.commands)
            )
        if state.size:
            columns.append(jacobian(lambda x: error(case, q, w, x), state))
    return np.hstack(columns)


def _blocks(case: Case) -> dict[str, slice]:
    """Column blocks of ``[dtheta, w, commands, state]``, each on its own scale."""
    m = case.commands.size
    blocks = {"attitude": slice(0, 3), "rate": slice(3, 6)}
    if m:
        blocks["commands"] = slice(6, 6 + m)
    meta = case.meta
    if meta[0]:
        blocks["bias"] = slice(6 + m, 6 + m + int(meta[0]))
    for name, slot, width in (("inertia", 1, 6), ("dipole", 3, 3), ("torque", 5, 3)):
        if meta[slot]:
            start = 6 + m + int(meta[slot + 1])
            blocks[name] = slice(start, start + width)
    return blocks


def _check(actual: np.ndarray, expected: np.ndarray, blocks: dict[str, slice]) -> float:
    worst = 0.0
    for name, columns in blocks.items():
        scale = np.abs(expected[:, columns]).max()
        if scale == 0.0:
            assert np.all(actual[:, columns] == 0.0), f"{name} block should be zero"
            continue
        error = float(np.abs(actual[:, columns] - expected[:, columns]).max())
        bound = TOLERANCE * scale + ROUNDING
        assert error < bound, f"{name} block: error {error:.2e}, scale {scale:.2e}"
        worst = max(worst, error / scale)
    return worst


def _analytic(result: tuple[np.ndarray, ...]) -> np.ndarray:
    _, _, phi, gamma, columns = result
    return np.hstack([phi, gamma.reshape(6, -1), columns.reshape(6, -1)])


# --- MEKF and augmented MEKF ----------------------------------------------


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("disturbance", DISTURBANCES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_mekf_transition(backend: str, disturbance: str, config: str) -> None:
    dt = CONFIGS[config][0]
    for seed in range(SEEDS):
        case = _rk4_case(disturbance, config, seed)
        result = transition(backend, case, dt)
        # The mean is propagate's, bit for bit.
        q_next, w_next = propagate(backend, case, case.q, case.w, case.state, dt)
        assert np.array_equal(result[0], q_next) and np.array_equal(result[1], w_next)
        _check(_analytic(result), _numerical_transition(backend, case, dt), _blocks(case))


@pytest.mark.parametrize("config", ["one_second", "substeps"])
@pytest.mark.parametrize("parameters", PARAMETERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_parameter_columns(backend: str, parameters: str, config: str) -> None:
    dt = CONFIGS[config][0]
    for seed in range(SEEDS):
        case = _rk4_case(PARAMETERS[parameters][4], config, seed, parameters)
        analytic = _analytic(transition(backend, case, dt))
        blocks = _blocks(case)
        if "bias" in blocks:
            assert np.all(analytic[:, blocks["bias"]] == 0.0)
        _check(analytic, _numerical_transition(backend, case, dt), blocks)


# --- EKF -------------------------------------------------------------------


def _numerical_ekf(backend: str, case: Case, dt: float) -> np.ndarray:
    """``[F, Gamma]`` of the EKF's mean in the raw seven-state."""
    steps = int(python_module("process_model").substeps(case.w, dt))
    q_ref = propagate(backend, case, case.q, case.w, case.state, dt, steps)[0]
    sign = 1.0 if np.dot(q_ref, case.q) >= 0.0 else -1.0

    def state(c: Case, x: np.ndarray) -> np.ndarray:
        q_next, w_next = propagate(
            backend, c, x[:4] / np.linalg.norm(x[:4]), x[4:], c.state, dt, steps
        )
        return np.concatenate([sign * q_next, w_next])

    x0 = np.concatenate([case.q, case.w])
    with np.errstate(over="ignore", invalid="ignore"):
        columns = [jacobian(lambda x: state(case, x), x0)]
        if case.commands.size:
            columns.append(jacobian(lambda u: state(replace(case, commands=u), x0), case.commands))
    return np.hstack(columns)


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("disturbance", DISTURBANCES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_ekf_dynamics_transition(backend: str, disturbance: str, config: str) -> None:
    dt = CONFIGS[config][0]
    for seed in range(SEEDS):
        case = _rk4_case(disturbance, config, seed)
        q_next, _, f, gamma = ekf_transition(backend, case, dt)
        assert np.dot(q_next, case.q) >= 0.0
        analytic = np.hstack([f, gamma.reshape(7, -1)])
        blocks = {"quaternion": slice(0, 4), "rate": slice(4, 7)}
        if case.commands.size:
            blocks["commands"] = slice(7, 7 + case.commands.size)
        _check(analytic, _numerical_ekf(backend, case, dt), blocks)


def _constant_rate(backend: str, q: np.ndarray, w: np.ndarray, dt: float) -> tuple[Any, Any]:
    if backend == "python":
        return python_module("attitude_ekf").constant_rate_transition(q, w, dt)
    return native_module(backend).ekf_constant_rate_transition(q, w, dt)


def _ekf_predict(backend: str, q: np.ndarray, w: np.ndarray, dt: float) -> np.ndarray:
    p, psd = np.eye(7) * 1e-4, np.eye(3) * 1e-8
    if backend == "python":
        result = python_module("attitude_ekf").predict(q, w, p, psd, dt)
    else:
        result = native_module(backend).ekf_predict(q, w, p, psd, dt)
    return np.asarray(result[0], dtype=float)


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_ekf_constant_rate_transition(backend: str, config: str) -> None:
    dt, angle = CONFIGS[config]
    rng = np.random.default_rng(7)
    for _ in range(4):
        q = random_quaternion(rng) * rng.uniform(0.5, 2.0)
        w = rng.normal(size=3)
        w *= angle / dt / np.linalg.norm(w)
        q_next, f = (np.asarray(x, dtype=float) for x in _constant_rate(backend, q, w, dt))
        # The mean is the prediction's.
        assert np.allclose(q_next, _ekf_predict(backend, q, w, dt), rtol=0.0, atol=1e-15)
        sign = 1.0 if np.dot(q_next, q) >= 0.0 else -1.0
        expected = jacobian(
            lambda x, s=sign: np.concatenate([s * _ekf_predict(backend, x[:4], x[4:], dt), x[4:]]),
            np.concatenate([q, w]),
        )
        _check(f, expected, {"quaternion": slice(0, 4), "rate": slice(4, 7)})
        reference = np.asarray(_constant_rate("python", q, w, dt)[1], dtype=float)
        assert relative_error(f, reference) < BACKEND_TOLERANCE


# --- The filters use them ----------------------------------------------------


def _random_covariance(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n)) * 1e-2
    return a @ a.T + np.eye(n) * 1e-4


@pytest.mark.parametrize("kind", ["predict_mekf", "predict_ekf", "predict_augmented"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_predictions_use_the_transition(backend: str, kind: str) -> None:
    """``P+`` moves by ``Phi dP Phi^T`` and the held noise by ``Gamma S Gamma^T``."""
    dt = 1.0
    parameters = "all" if kind == "predict_augmented" else None
    case = _rk4_case("mixed", "substeps", 0, parameters)
    rng = np.random.default_rng(3)
    if kind == "predict_ekf":
        q_next, w_next, phi, gamma = ekf_transition(backend, case, dt)
        n = 7
    else:
        q_next, w_next, phi6, gamma, columns = transition(backend, case, dt)
        n = 6 + case.state.size
        phi = np.eye(n)
        phi[:6, :6] = phi6
        phi[:6, 6:] = columns.reshape(6, -1)
        gamma = np.vstack([gamma, np.zeros((n - 6, gamma.shape[1]))])
    p0 = _random_covariance(rng, n)
    p1 = p0 + _random_covariance(rng, n)
    if kind == "predict_ekf":
        # The EKF keeps P in the tangent space of q.
        basis = np.eye(7)
        basis[:4, :4] -= np.outer(case.q, case.q)
        p0, p1 = basis @ p0 @ basis, basis @ p1 @ basis
    psd = np.diag([2e-9, 3e-9, 4e-9])
    sigma = rng.uniform(1e-5, 1e-4, case.commands.size)
    zero = np.zeros(case.commands.size)
    a = predict(backend, kind, case, p0, dt, psd, zero)
    b = predict(backend, kind, case, p1, dt, psd, zero)
    c = predict(backend, kind, case, p0, dt, psd, sigma)
    # The mean is propagate's.
    assert np.array_equal(a[0], q_next) and np.array_equal(a[1], w_next)
    expected = phi @ (p1 - p0) @ phi.T
    assert relative_error(b[2] - a[2], expected) < 1e-12
    held = gamma @ np.diag(sigma**2) @ gamma.T
    assert np.abs(held).max() > 0.0
    assert relative_error(c[2] - a[2], held) < 1e-9
    if backend != "python":
        reference = predict("python", kind, case, p1, dt, psd, sigma)
        actual = predict(backend, kind, case, p1, dt, psd, sigma)
        for x, y in zip(actual, reference, strict=True):
            assert relative_error(x, y) < BACKEND_TOLERANCE


# --- Backends agree ---------------------------------------------------------


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("parameters", [*PARAMETERS, None])
def test_backends_agree(parameters: str | None, config: str) -> None:
    dt = CONFIGS[config][0]
    disturbance = "mixed" if parameters is None else PARAMETERS[parameters][4]
    case = _rk4_case(disturbance, config, 5, parameters)
    expected = transition("python", case, dt)
    expected_ekf = ekf_transition("python", case, dt)
    for backend in ("cpp", "rust"):
        actual = (*transition(backend, case, dt), *ekf_transition(backend, case, dt))
        for x, y in zip(actual, (*expected, *expected_ekf), strict=True):
            assert x.shape == y.shape
            if y.size:
                assert relative_error(x, y) < BACKEND_TOLERANCE


# --- The standalone augmented MEKF prediction -------------------------------


def _standalone_transition(backend: str, case: Any, dt: float) -> tuple[np.ndarray, ...]:
    arguments = (*case.arguments(case.q, case.w, case.aug_state), dt)
    if backend == "python":
        result = python_module("augmented_attitude_mekf").rk4_transition_state(*arguments)
    else:
        result = native_module(backend).standalone_transition(*arguments)
    return tuple(np.asarray(x, dtype=float) for x in result)


def _standalone_mean(
    backend: str, case: Any, q: np.ndarray, w: np.ndarray, aug: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """The mean of ``predict_augmented``, the filter's own prediction."""
    module = (
        python_module("augmented_attitude_mekf") if backend == "python" else native_module(backend)
    )
    n = 6 + aug.size
    q_next, w_next, _, _ = module.predict_augmented(
        q,
        w,
        aug,
        np.eye(n) * 1e-4,
        np.zeros((3, 3)),
        np.zeros(aug.size),
        case.aug_meta,
        case.nominal_inertia,
        case.applied_torque,
        case.wheel_momentum,
        case.mag_field_i,
        dt,
    )
    return np.asarray(q_next, dtype=float), np.asarray(w_next, dtype=float)


@pytest.mark.parametrize("dt", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("config", STANDALONE)
@pytest.mark.parametrize("backend", BACKENDS)
def test_standalone_transition(backend: str, config: str, dt: float) -> None:
    for seed in range(SEEDS):
        _check_standalone(backend, random_standalone(config, seed), dt)


def _check_standalone(backend: str, case: Any, dt: float) -> None:
    q_next, w_next, rows = _standalone_transition(backend, case, dt)
    q, w, aug = case.q, case.w, case.aug_state
    mean = _standalone_mean(backend, case, q, w, aug, dt)
    assert np.array_equal(q_next, mean[0]) and np.array_equal(w_next, mean[1])

    def error(x_q: np.ndarray, x_w: np.ndarray, x_a: np.ndarray) -> np.ndarray:
        mean_q, mean_w = _standalone_mean(backend, case, x_q, x_w, x_a, dt)
        return _error(mean_q, q_next, mean_w)

    expected = np.hstack(
        [
            left_attitude_jacobian(lambda x: error(x, w, aug), q),
            jacobian(lambda x: error(q, x, aug), w),
            jacobian(lambda x: error(q, w, x), aug),
        ]
    )
    blocks = {"attitude": slice(0, 3), "rate": slice(3, 6)}
    meta = case.aug_meta
    if meta[0]:
        blocks["bias"] = slice(6, 6 + int(meta[0]))
    for name, slot, width in (("inertia", 1, 6), ("dipole", 3, 3), ("torque", 5, 3)):
        if meta[slot]:
            blocks[name] = slice(6 + int(meta[slot + 1]), 6 + int(meta[slot + 1]) + width)
    _check(rows, expected, blocks)
    reference = _standalone_transition("python", case, dt)[2]
    assert relative_error(rows, reference) < BACKEND_TOLERANCE
