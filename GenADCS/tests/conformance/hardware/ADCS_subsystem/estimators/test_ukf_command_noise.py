"""The unscented filters carry held command noise through the exact RK4 derivative.

Issue #926. The sequential UKF, the square-root UKF, the batched UKF and the
augmented UKF and SRUKF draw sigma points over the state only; actuator
command noise (``control_noise``), held over the step, is added as
``Gamma Q_u Gamma^T``. ``Gamma`` used to be the zero-order hold of the
dynamics frozen at the step start, ``int_0^dt exp(F s) B ds``. It is now the
derivative of the RK4 step the prior mean takes with respect to the held
commands, from the same chain as the EKF's and the MEKFs' (issue #882,
part 4), so the term describes the propagation the filter performs.

Checked here, on Python, C++ and Rust:

* the covariance a prediction gains from command noise (the prediction minus
  the same prediction without it) is ``Gamma Q_u Gamma^T`` with ``Gamma``
  from Richardson-extrapolated differences (``_numerical_jacobian``) of the
  backend's own ``propagate`` with respect to the commands, for
  magnetorquers, wheels and both, at steps of 0.1 to 2 s and 1 to 23
  substeps, with the parameters of the augmented filters at their mean;
* on the Python backend, that covariance against the sample covariance of
  the real propagation under sampled command errors, at a 10 s step; the
  zero-order hold fails the same comparison;
* the backends agree, and the square-root filters with the full-covariance
  ones.

The reference is good to ``TOLERANCE`` (1e-9) of the largest entry of each
command's column plus ``ROUNDING`` (1e-12), as in ``test_rk4_transition``.
The bound on the covariance is that error carried through
``Gamma Q_u Gamma^T``, plus the rounding of the predicted covariance. Over
these cases the largest difference is 4 % of the bound; in each 3x3 block
(attitude, rate, their cross terms) it is 1.1e-9 of the block's largest
entry (attitude block, magnetorquers, 0.1 s step, where the reference's
rounding shows) and below 5e-10 elsewhere. The zero-order hold differs from
the derivative by 0.3 % (0.1 s step) to 110 % (2.25 rad per step) and
misses the bound by factors of 9e4 to 5e8.

The command noise is drawn large against the prior so that the difference of
two predicted covariances keeps its digits: the term is exactly quadratic in
the noise, so its size does not matter for what is checked.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.matrix_exponential import matrix_exponential
from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    random_quaternion,
    relative_error,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.test_dynamics_jacobians import (
    BACKENDS,
    Case,
    _meta,  # pyright: ignore[reportPrivateUsage] -- the parameter layouts of the cases there
    native_module,
    python_module,
    random_case,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.test_rk4_transition import (
    BACKEND_TOLERANCE,
    CONFIGS,
    ROUNDING,
    SEEDS,
    TOLERANCE,
    _error,  # pyright: ignore[reportPrivateUsage] -- the same cases and left error as there
    _python_model,  # pyright: ignore[reportPrivateUsage]
    _rk4_case,  # pyright: ignore[reportPrivateUsage]
    propagate,
)

# The filters' predictions, by their name in the native test hook
# ``process_jacobians``; in Python the same kernels are called directly.
PLAIN = ("predict_ukf", "predict_srukf", "predict_batched_ukf")
AUGMENTED = ("predict_augmented_ukf", "predict_augmented_srukf")
FILTERS = (*PLAIN, *AUGMENTED)
# Actuators: the torque case of ``test_dynamics_jacobians`` and, for the
# augmented filters, the parameters estimated with it.
ACTUATORS: dict[str, tuple[str, str]] = {
    "magnetorquers": ("magnetorquer", "residual_dipole"),
    "wheels": ("wheels", "inertia"),
    "both": ("mixed", "all"),
}
# The square-root filter of each full-covariance one.
SQUARE_ROOT = {"predict_ukf": "predict_srukf", "predict_augmented_ukf": "predict_augmented_srukf"}
# Rounding of a predicted covariance entry, in units of sqrt(P_ii P_jj): the
# square-root filters form it from a QR factor of about fifty rows.
COVARIANCE_ROUNDING = 256 * np.finfo(float).eps
# One-sigma command noise: wheel torque [N m] and magnetorquer dipole [A m^2].
WHEEL_NOISE = 1e-4
MAGNETORQUER_NOISE = 0.5
PSD = np.diag([2e-9, 3e-9, 4e-9])
ZERO = np.zeros(3)


def predict(
    backend: str, kind: str, case: Case, p: np.ndarray, dt: float, control_noise: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(q+, w+, P+)`` of an unscented filter's process-model prediction.

    ``control_noise`` is the standard deviation of each held command; the
    filters use their default sigma-point tuning.
    """
    aug = np.zeros(case.state.size)
    if backend != "python":
        result = native_module(backend).process_jacobians(
            kind,
            **case.native_arguments(),
            q=case.q,
            w=case.w,
            state=case.state,
            dt=dt,
            control_noise=control_noise,
            p=p,
            acceleration_psd=PSD,
            aug_psd=aug,
        )
    elif kind in PLAIN:
        module = {
            "predict_ukf": "attitude_sequential_ukf",
            "predict_srukf": "attitude_sequential_srukf",
            "predict_batched_ukf": "attitude_batched_ukf",
        }[kind]
        result = python_module(module).predict_dynamics(
            case.q, case.w, p, PSD, dt, _python_model(case, control_noise), case.inputs()
        )
    else:
        module = python_module(kind.replace("predict_augmented", "augmented_attitude"))
        dynamics = (_python_model(case, control_noise), case.inputs())
        prior = (case.q, case.w, case.state, p, PSD, aug, case.meta)
        # Inertia, torque, momentum and field of the standalone prediction:
        # unused with a process model.
        standalone = (case.inertia, ZERO, ZERO, ZERO)
        q, w, _, covariance = getattr(module, kind)(
            *prior, *standalone, dt, 1.0, 2.0, None, dynamics
        )
        result = (q, w, covariance)
    q_next, w_next, covariance = (np.asarray(x, dtype=float) for x in result)
    return q_next, w_next, covariance


def _case(kind: str, actuators: str, config: str, seed: int) -> Case:
    disturbance, parameters = ACTUATORS[actuators]
    return _rk4_case(disturbance, config, seed, parameters if kind in AUGMENTED else None)


def _prior(rng: np.random.Generator, n: int, scale: float = 1e-5) -> np.ndarray:
    """A random covariance of about ``n scale^2`` per state.

    The default is small against the command noise of :func:`_noise`.
    """
    a = rng.normal(size=(n, n)) * scale
    return a @ a.T + np.eye(n) * scale**2


def _noise(rng: np.random.Generator, case: Case) -> np.ndarray:
    """A random one-sigma noise per command, wheels then magnetorquers."""
    n_w = case.wheel_axes.shape[0]
    scale = np.concatenate(
        [np.full(n_w, WHEEL_NOISE), np.full(case.mtq_axes.shape[0], MAGNETORQUER_NOISE)]
    )
    return scale * rng.uniform(0.5, 1.5, scale.size)


def _numerical_gamma(backend: str, case: Case, dt: float) -> np.ndarray:
    """``d [dtheta+, w+] / d commands`` of the backend's ``propagate``, by differences."""
    q, w, state = case.q, case.w, case.state
    reference = propagate(backend, case, q, w, state, dt)[0]

    def error(commands: np.ndarray) -> np.ndarray:
        q_next, w_next = propagate(backend, replace(case, commands=commands), q, w, state, dt)
        return _error(q_next, reference, w_next)

    # numdifftools also tries large steps, which can overflow; it discards them.
    with np.errstate(over="ignore", invalid="ignore"):
        return jacobian(error, case.commands)


@cache
def _reference_gamma(
    backend: str, augmented: bool, actuators: str, config: str, seed: int
) -> np.ndarray:
    """The reference ``Gamma`` of a case, shared by the filters that predict it."""
    kind = AUGMENTED[0] if augmented else PLAIN[0]
    return _numerical_gamma(backend, _case(kind, actuators, config, seed), CONFIGS[config][0])


def _held(
    backend: str, kind: str, case: Case, p: np.ndarray, dt: float, sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(P+ with command noise, the part of it that the command noise adds)``."""
    quiet = predict(backend, kind, case, p, dt, np.zeros(sigma.size))
    noisy = predict(backend, kind, case, p, dt, sigma)
    # Command noise does not move the mean.
    assert np.array_equal(quiet[0], noisy[0]) and np.array_equal(quiet[1], noisy[1])
    return noisy[2], noisy[2] - quiet[2]


def _command_covariance_error(
    held: np.ndarray, covariance: np.ndarray, gamma: np.ndarray, sigma: np.ndarray
) -> float:
    """Largest error of ``held`` against ``gamma Q_u gamma^T``, over its bound.

    The reference is good to ``b_k = TOLERANCE max|gamma_k| + ROUNDING`` in
    each entry of its column ``gamma_k`` (one command, differenced on its own
    steps). Carried through the product, entry ``(i, j)`` is good to
    ``sum_k s_k^2 b_k (|gamma_ik| + |gamma_jk| + b_k)``; to that the rounding
    of the predicted covariance is added, ``COVARIANCE_ROUNDING
    sqrt(P_ii P_jj)``. Rows and columns of augmented parameters gain nothing.
    """
    variance = sigma**2
    expected = np.zeros_like(held)
    expected[:6, :6] = (gamma * variance) @ gamma.T
    b = TOLERANCE * np.abs(gamma).max(axis=0) + ROUNDING
    reach = np.zeros(held.shape[0])
    reach[:6] = np.abs(gamma) @ (variance * b)
    bound = reach[:, None] + reach[None, :]
    bound[:6, :6] += variance @ (b * b)
    spread = np.sqrt(np.diag(covariance))
    bound += COVARIANCE_ROUNDING * np.outer(spread, spread)
    return float(np.max(np.abs(held - expected) / bound))


# --- The command noise uses the derivative of the step ----------------------


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("actuators", ACTUATORS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_command_noise_uses_the_derivative_of_the_step(
    backend: str, kind: str, actuators: str, config: str
) -> None:
    dt = CONFIGS[config][0]
    for seed in range(SEEDS):
        case = _case(kind, actuators, config, seed)
        rng = np.random.default_rng(100 + seed)
        p = _prior(rng, 6 + case.state.size)
        sigma = _noise(rng, case)
        covariance, held = _held(backend, kind, case, p, dt, sigma)
        gamma = _reference_gamma(backend, kind in AUGMENTED, actuators, config, seed)
        # The term is there, in the attitude and in the rate.
        assert np.all(np.diag(held)[:6] > 0.0)
        assert _command_covariance_error(held, covariance, gamma, sigma) < 1.0


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_one_noisy_command_adds_its_column(backend: str, kind: str) -> None:
    """A single noisy wheel among quiet actuators adds ``s^2 g g^T``, ``g`` its column."""
    dt = CONFIGS["substeps"][0]
    case = _case(kind, "both", "substeps", 0)
    p = _prior(np.random.default_rng(5), 6 + case.state.size)
    sigma = np.zeros(case.commands.size)
    sigma[1] = WHEEL_NOISE
    covariance, held = _held(backend, kind, case, p, dt, sigma)
    gamma = _reference_gamma(backend, kind in AUGMENTED, "both", "substeps", 0)
    assert _command_covariance_error(held, covariance, gamma, sigma) < 1.0


# --- Backends and square-root forms agree ----------------------------------


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("actuators", ACTUATORS)
@pytest.mark.parametrize("kind", FILTERS)
def test_backends_agree(kind: str, actuators: str, config: str) -> None:
    dt = CONFIGS[config][0]
    case = _case(kind, actuators, config, 5)
    rng = np.random.default_rng(7)
    # Sigma points a few 1e-3 from the mean: closer ones lose digits in the
    # attitude differences, which each backend rounds its own way.
    p = _prior(rng, 6 + case.state.size, 1e-3)
    sigma = _noise(rng, case)
    expected = predict("python", kind, case, p, dt, sigma)
    for backend in ("cpp", "rust"):
        actual = predict(backend, kind, case, p, dt, sigma)
        for x, y in zip(actual, expected, strict=True):
            assert relative_error(x, y) < BACKEND_TOLERANCE


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("actuators", ACTUATORS)
@pytest.mark.parametrize("kind", SQUARE_ROOT)
@pytest.mark.parametrize("backend", BACKENDS)
def test_square_root_filters_agree(backend: str, kind: str, actuators: str, config: str) -> None:
    """The noise enters the QR as one Cholesky factor; ``S S^T`` is the full prediction.

    The absolute 1e-12 is the tolerance of the existing comparison of the two
    filters' predictions (``test_srukf``). The covariances here are about
    1e-5, and agree to 1e-15 of their largest entry; the tolerance on that is
    1e-12.
    """
    dt = CONFIGS[config][0]
    case = _case(kind, actuators, config, 3)
    rng = np.random.default_rng(11)
    p = _prior(rng, 6 + case.state.size, 1e-3)
    sigma = _noise(rng, case)
    full = predict(backend, kind, case, p, dt, sigma)
    root = predict(backend, SQUARE_ROOT[kind], case, p, dt, sigma)
    for x, y in zip(root, full, strict=True):
        np.testing.assert_allclose(x, y, rtol=0.0, atol=1e-12)
    assert relative_error(root[2], full[2]) < BACKEND_TOLERANCE


def test_batched_filter_predicts_as_the_sequential_one() -> None:
    case = _case("predict_ukf", "both", "substeps", 2)
    rng = np.random.default_rng(13)
    p = _prior(rng, 6)
    sigma = _noise(rng, case)
    dt = CONFIGS["substeps"][0]
    for backend in BACKENDS:
        sequential = predict(backend, "predict_ukf", case, p, dt, sigma)
        batched = predict(backend, "predict_batched_ukf", case, p, dt, sigma)
        for x, y in zip(batched, sequential, strict=True):
            assert relative_error(x, y) < BACKEND_TOLERANCE


# --- Monte Carlo reference, and why the zero-order hold went ----------------

# A 10 s step turning 1.75 rad (10 deg/s, 18 substeps).
LONG_STEP = (10.0, 1.75)
SAMPLES = 1000
# Standard errors allowed on each entry of the sample covariance.
SIGMAS = 4.0
# One-sigma command error of the samples: dipole [A m^2] and wheel torque [N m].
SAMPLED_NOISE = {"magnetorquers": 1e-3, "wheels": 1e-6}


def _long_step_case(actuators: str, augmented: bool) -> Case:
    """Magnetorquers or wheels alone over ``LONG_STEP``.

    The augmented filters estimate a residual dipole (magnetorquers) or the
    inertia (wheels), with the mean at the value of the plain model (no
    dipole; its inertia), so that all five filters predict the same step.
    """
    dt, angle = LONG_STEP
    case = random_case(ACTUATORS[actuators][0], 1)
    rng = np.random.default_rng(2001)
    w = rng.normal(size=3)
    case = replace(case, q=random_quaternion(rng), w=w * angle / dt / np.linalg.norm(w))
    if not augmented:
        return case
    if actuators == "wheels":
        j = case.inertia
        state = np.array([j[0, 0], j[1, 1], j[2, 2], j[0, 1], j[0, 2], j[1, 2]])
        return replace(case, meta=_meta(0, True, False, False), state=state)
    return replace(case, meta=_meta(0, False, True, False), state=np.zeros(3))


@cache
def _sample_covariance(actuators: str) -> np.ndarray:
    """Second moment of the error of ``propagate`` under sampled command errors."""
    dt = LONG_STEP[0]
    case = _long_step_case(actuators, False)
    q_reference, w_reference = propagate("python", case, case.q, case.w, case.state, dt)
    rng = np.random.default_rng(23)
    errors = np.empty((SAMPLES, 6))
    for i in range(SAMPLES):
        commands = case.commands + SAMPLED_NOISE[actuators] * rng.normal(size=case.commands.size)
        q_next, w_next = propagate(
            "python", replace(case, commands=commands), case.q, case.w, case.state, dt
        )
        errors[i] = _error(q_next, q_reference, w_next - w_reference)
    return errors.T @ errors / SAMPLES


def _zero_order_hold(case: Case, dt: float) -> np.ndarray:
    """The earlier ``Gamma = int_0^dt exp(F s) B ds``, ``F`` and ``B`` at the step start."""
    f, b = python_module("process_model").error_jacobians(
        case.q, case.w, case.python_model(), case.inputs()
    )
    m = b.shape[1]
    block = np.zeros((6 + m, 6 + m))
    block[:6, :6], block[:6, 6:] = f, b
    return matrix_exponential(block * dt)[:6, 6:]


def _sampling_error(sample: np.ndarray, candidate: np.ndarray) -> float:
    """Largest ``|sample - candidate|`` in standard errors of the sample.

    For ``SAMPLES`` Gaussian vectors of covariance ``C``, entry ``(i, j)`` of
    their second moment has variance ``(C_ii C_jj + C_ij^2) / SAMPLES``.
    """
    diagonal = np.diag(candidate)
    deviation = np.sqrt((np.outer(diagonal, diagonal) + candidate**2) / SAMPLES)
    return float(np.max(np.abs(sample - candidate) / deviation))


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("actuators", SAMPLED_NOISE)
def test_command_noise_matches_sampled_command_errors(actuators: str, kind: str) -> None:
    """Over a long step the filter's term is the covariance of the real propagation.

    ``SAMPLES`` command errors are drawn (fixed seed) and each is held
    through the real ``propagate``; the second moment of the resulting state
    errors is compared entry by entry with the term the filter adds. With
    1000 samples a variance is known to 4.5 % (one standard error). The
    tolerance is ``SIGMAS`` = 4 standard errors on each of the 21 distinct
    entries, which a correct covariance exceeds with probability 1e-3 for a
    fresh seed. The sampled errors move the state by less than 1e-3 rad and
    rad/s, so the terms the linearisation leaves out are below 1e-3 of the
    covariance, far inside the sampling error; 1000 samples keep the test to
    a few seconds without Numba.

    The filters' term is 2.1 (magnetorquers) and 2.6 (wheels) standard
    errors from the samples. The zero-order hold of the dynamics frozen at
    the step start, which the filters used before, differs from the
    derivative of this step by 72 % and 33 % of its largest entry and is 313
    and 60 standard errors away: that is why it went.
    """
    dt = LONG_STEP[0]
    plain = _long_step_case(actuators, False)
    case = _long_step_case(actuators, kind in AUGMENTED)
    # The augmented filters' mean takes the plain filters' step (the bus
    # inertia is rebuilt from the estimated one: rounding only).
    for x, y in zip(
        propagate("python", case, case.q, case.w, case.state, dt),
        propagate("python", plain, plain.q, plain.w, plain.state, dt),
        strict=True,
    ):
        assert relative_error(x, y) < BACKEND_TOLERANCE
    sigma = np.full(case.commands.size, SAMPLED_NOISE[actuators])
    p = _prior(np.random.default_rng(17), 6 + case.state.size)
    held = _held("python", kind, case, p, dt, sigma)[1][:6, :6]
    sample = _sample_covariance(actuators)
    assert _sampling_error(sample, held) < SIGMAS
    gamma = _zero_order_hold(plain, dt)
    assert _sampling_error(sample, (gamma * sigma**2) @ gamma.T) > 3.0 * SIGMAS
