"""Analytic dynamics Jacobians of the attitude filters against numerical ones.

Issue #882, sites S4, S6 and S8: the continuous-time rate equations used to
be differenced with one central step of 1e-6. They are now formulas, checked
here on Python, C++ and Rust:

* S4, the process model's ``d(wdot)/d(dtheta)`` (left attitude error
  ``q_true = Exp(dtheta) q``) of every attitude-dependent torque the filters
  model: magnetorquer command, residual dipole, gravity gradient,
  projected-area drag and SRP (in and out of eclipse), alone and mixed with
  wheels and thruster torque, together with the analytic ``d(wdot)/dw``;
* S6, the simulation path's (``AugmentedProcess``) columns
  ``d(wdot)/d(p)`` for every augmented parameter kind: sensor biases,
  inertia (with and without gravity gradient, which reads the inertia),
  residual dipole and external torque;
* S8, the standalone augmented MEKF prediction ``d(wdot)/d[dtheta, w, aug]``.

The reference is ``_numerical_jacobian``: Richardson-extrapolated central
differences (numdifftools) of each backend's own angular acceleration. Its
accuracy is set by rounding of the whole acceleration (mostly the
gyroscopic term) against the smaller torque derivatives: over these cases
the largest difference from the formulas is 2.7e-11 of the largest entry of
a block (SRP in eclipse; 1e-11 for the parameter columns, 5e-12 for the
standalone prediction). The tolerance, 1e-10, is below the error of the old
single 1e-6 step on the same blocks (3e-10 to 5e-8). The backends evaluate
the same formulas and agree to 1e-15; the tolerance is 1e-12.

Random attitudes keep every drag and SRP panel at least 0.05 from grazing
incidence, where the panel switches on or off and the derivative jumps;
``test_panel_switching`` covers the switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.tests.conformance._numerical_jacobian import (
    jacobian,
    left_attitude_jacobian,
    quaternion_exp,
    quaternion_multiply,
    random_quaternion,
    relative_error,
)

BACKENDS = ("python", "cpp", "rust")
CASES = 8
TOLERANCE = 1e-10
# Rounding differences only: the backends evaluate the same formula.
BACKEND_TOLERANCE = 1e-12
# Smallest |n . direction| of a drag or SRP panel in the random cases.
GRAZING_MARGIN = 0.05
MU = 3.986004418e14
GRAVITY_GRADIENT, RESIDUAL_DIPOLE, DRAG, SRP, THRUSTER = 1, 2, 4, 8, 16
_ESTIMATOR = "GenADCS.backends.{}.hardware.ADCS_subsystem.estimator.attitude_estimator"

# Disturbance flags, magnetorquers and wheels of each torque case.
DISTURBANCES: dict[str, tuple[int, bool, bool]] = {
    "magnetorquer": (0, True, False),
    "residual_dipole": (RESIDUAL_DIPOLE, False, False),
    "gravity_gradient": (GRAVITY_GRADIENT, False, False),
    "drag": (DRAG, False, False),
    "srp": (SRP, False, False),
    "srp_eclipse": (SRP, False, False),
    "wheels": (0, False, True),
    "thruster": (THRUSTER, False, False),
    "mixed": (GRAVITY_GRADIENT | RESIDUAL_DIPOLE | DRAG | SRP | THRUSTER, True, True),
}
# Augmented blocks (biases, inertia, dipole, torque) and disturbances.
PARAMETERS: dict[str, tuple[int, bool, bool, bool, str]] = {
    "bias": (3, False, False, False, "mixed"),
    "inertia": (0, True, False, False, "wheels"),
    "inertia_gravity_gradient": (0, True, False, False, "gravity_gradient"),
    "residual_dipole": (0, False, True, False, "magnetorquer"),
    "external_torque": (0, False, False, True, "thruster"),
    "all": (2, True, True, True, "mixed"),
}


def python_module(name: str) -> Any:
    return import_module(f"{_ESTIMATOR.format('python')}.{name}")


def native_module(backend: str) -> Any:
    base = _ESTIMATOR.format(backend)
    return import_module(f"{base}._attitude_estimator" if backend == "cpp" else base)


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _meta(n_bias: int, inertia: bool, dipole: bool, torque: bool) -> np.ndarray:
    index = n_bias
    meta = [n_bias, 0, 0, 0, 0, 0, 0, 0]
    for slot, on, width in ((1, inertia, 6), (3, dipole, 3), (5, torque, 3)):
        if on:
            meta[slot], meta[slot + 1] = 1, index
            index += width
    meta[7] = index
    return np.array(meta, dtype=np.int64)


@dataclass
class Case:
    """One process model, its inputs and the state it is linearised at."""

    flags: int
    inertia: np.ndarray
    wheel_axes: np.ndarray
    wheel_inertias: np.ndarray
    mtq_axes: np.ndarray
    normals: np.ndarray
    arms: np.ndarray
    areas: np.ndarray
    drag_coefficients: np.ndarray
    optical_coefficients: np.ndarray
    dipole: np.ndarray
    commands: np.ndarray
    momentum: np.ndarray
    start: np.ndarray
    end: np.ndarray
    meta: np.ndarray
    q: np.ndarray
    w: np.ndarray
    state: np.ndarray
    _python_model: Any = field(default=None, repr=False)

    def native_arguments(self) -> dict[str, Any]:
        return {
            "flags": self.flags,
            "inertia": self.inertia,
            "wheel_axes": self.wheel_axes,
            "wheel_inertias": self.wheel_inertias,
            "mtq_axes": self.mtq_axes,
            "normals": self.normals,
            "arms": self.arms,
            "areas": self.areas,
            "drag_coefficients": self.drag_coefficients,
            "optical_coefficients": self.optical_coefficients,
            "dipole": self.dipole,
            "mu": MU,
            "commands": self.commands,
            "momentum": self.momentum,
            "start": self.start,
            "end": self.end,
            "meta": self.meta,
        }

    def python_model(self) -> Any:
        if self._python_model is None:
            self._python_model = python_module("process_model").process_model(
                1,
                self.flags,
                self.inertia,
                self.wheel_axes,
                self.wheel_inertias,
                self.mtq_axes,
                np.zeros(self.wheel_axes.shape[0] + self.mtq_axes.shape[0]),
                self.normals,
                self.arms,
                self.areas,
                self.drag_coefficients,
                self.optical_coefficients,
                self.dipole,
                MU,
            )
        return self._python_model

    def inputs(self) -> tuple[np.ndarray, ...]:
        return (self.commands, self.momentum, self.start, self.end)

    def directions(self, q: np.ndarray) -> list[np.ndarray]:
        """Body-frame flow and Sun directions the panels see at ``q``."""
        dcm = python_module("process_model").quaternion_to_dcm(q)
        result: list[np.ndarray] = []
        if self.flags & DRAG:
            result.append(dcm @ self.start[3:6] / np.linalg.norm(self.start[3:6]))
        if self.flags & SRP:
            sun = self.end[9:12] - self.start[0:3]
            result.append(dcm @ sun / np.linalg.norm(sun))
        return result


def random_case(disturbance: str, seed: int, parameters: str | None = None) -> Case:
    """A random model, environment and state; panels away from grazing incidence."""
    rng = np.random.default_rng(seed)
    flags, magnetorquers, wheels = DISTURBANCES[disturbance]
    n_panels = 6
    inertia = np.diag(rng.uniform(0.05, 0.2, 3))
    off = rng.uniform(-0.005, 0.005, 3)
    inertia[0, 1] = inertia[1, 0] = off[0]
    inertia[0, 2] = inertia[2, 0] = off[1]
    inertia[1, 2] = inertia[2, 1] = off[2]
    n_w = 3 if wheels else 0
    wheel_axes = np.array([_unit(rng) for _ in range(n_w)]).reshape(-1, 3)
    mtq_axes = np.eye(3) if magnetorquers else np.zeros((0, 3))
    position = _unit(rng) * 7.0e6
    start = np.zeros(17)
    end = np.zeros(17)
    start[0:3], end[0:3] = position, position + _unit(rng) * 7.5e3
    start[3:6] = end[3:6] = _unit(rng) * 7.6e3
    start[6:9] = rng.normal(size=3) * 3e-5
    end[6:9] = start[6:9] + rng.normal(size=3) * 1e-7
    end[9:12] = _unit(rng) * 1.496e11
    end[12] = 1e-11
    end[13] = 0.35 if disturbance == "srp_eclipse" else 1.0
    end[14:17] = rng.normal(size=3) * 1e-5
    meta = np.zeros(8, dtype=np.int64)
    state = np.zeros(0)
    if parameters is not None:
        n_bias, with_inertia, with_dipole, with_torque, _ = PARAMETERS[parameters]
        meta = _meta(n_bias, with_inertia, with_dipole, with_torque)
        state = rng.normal(size=int(meta[7])) * 0.01
        if with_inertia:
            j = inertia * rng.uniform(0.9, 1.1)
            state[meta[2] : meta[2] + 6] = [j[0, 0], j[1, 1], j[2, 2], j[0, 1], j[0, 2], j[1, 2]]
        if with_torque:
            state[meta[6] : meta[6] + 3] = rng.normal(size=3) * 1e-5
    case = Case(
        flags=flags,
        inertia=inertia,
        wheel_axes=wheel_axes,
        wheel_inertias=rng.uniform(1e-5, 1e-4, n_w),
        mtq_axes=mtq_axes,
        normals=np.array([_unit(rng) for _ in range(n_panels)]),
        arms=rng.normal(size=(n_panels, 3)) * 0.1,
        areas=rng.uniform(0.01, 0.1, n_panels),
        drag_coefficients=rng.uniform(1.8, 2.6, n_panels),
        optical_coefficients=rng.dirichlet(np.ones(3), n_panels),
        dipole=rng.normal(size=3) * 0.02,
        commands=np.concatenate([rng.normal(size=n_w) * 1e-4, rng.normal(size=3) * 0.2])[
            : n_w + mtq_axes.shape[0]
        ],
        momentum=rng.normal(size=n_w) * 1e-2,
        start=start,
        end=end,
        meta=meta,
        q=np.array([1.0, 0.0, 0.0, 0.0]),
        w=rng.normal(size=3) * 0.01,
        state=state,
    )
    for _ in range(10_000):
        q = random_quaternion(rng)
        if all(
            np.all(np.abs(case.normals @ direction) > GRAZING_MARGIN)
            for direction in case.directions(q)
        ):
            return replace(case, q=q, _python_model=None)
    raise AssertionError("no attitude away from grazing incidence")


def process_rate(backend: str, case: Case, q: np.ndarray, w: np.ndarray, state: np.ndarray):
    """(wdot, [d/d dtheta, d/d w, d/d state]) of one backend's process model."""
    if backend == "python":
        model = case.python_model()
        augmented = python_module("augmented_process")
        process = python_module("process_model")
        inputs = case.inputs()
        rate = augmented.acceleration(q, w, state, case.meta, model, inputs)
        local, interval = augmented.at_parameters(state, case.meta, model, inputs)
        f, _ = process.error_jacobians(q, w, local, interval)
        columns = augmented.parameter_jacobian(q, w, state, case.meta, model, inputs)
        return np.asarray(rate), np.hstack([f[3:], columns])
    rate, matrix = native_module(backend).process_rate(
        **case.native_arguments(), q=q, w=w, state=state
    )
    return np.asarray(rate, dtype=float), np.asarray(matrix, dtype=float)


def _numerical_process(backend: str, case: Case) -> np.ndarray:
    q, w, state = case.q, case.w, case.state
    columns = [
        left_attitude_jacobian(lambda x: process_rate(backend, case, x, w, state)[0], q),
        jacobian(lambda x: process_rate(backend, case, q, x, state)[0], w),
    ]
    if state.size:
        columns.append(jacobian(lambda x: process_rate(backend, case, q, w, x)[0], state))
    return np.hstack(columns)


def _blocks(meta: np.ndarray) -> dict[str, slice]:
    """Column blocks of ``[dtheta, w, state]``, each judged on its own scale."""
    blocks = {"attitude": slice(0, 3), "rate": slice(3, 6)}
    if meta[0]:
        blocks["bias"] = slice(6, 6 + int(meta[0]))
    for name, slot, width in (("inertia", 1, 6), ("dipole", 3, 3), ("torque", 5, 3)):
        if meta[slot]:
            blocks[name] = slice(6 + int(meta[slot + 1]), 6 + int(meta[slot + 1]) + width)
    return blocks


def _check_blocks(actual: np.ndarray, expected: np.ndarray, meta: np.ndarray) -> None:
    for name, columns in _blocks(meta).items():
        error = relative_error(actual[:, columns], expected[:, columns])
        assert error < TOLERANCE, f"{name} block: relative error {error:.2e}"


@pytest.mark.parametrize("disturbance", DISTURBANCES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_torque_attitude_and_rate_blocks(backend: str, disturbance: str) -> None:
    for seed in range(CASES):
        case = random_case(disturbance, seed)
        analytic = process_rate(backend, case, case.q, case.w, case.state)[1]
        if disturbance in ("wheels", "thruster"):
            # Body-fixed torques: no attitude dependence.
            assert np.all(analytic[:, :3] == 0.0)
        else:
            assert np.abs(analytic[:, :3]).max() > 0.0
        _check_blocks(analytic, _numerical_process(backend, case), case.meta)


@pytest.mark.parametrize("parameters", PARAMETERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_parameter_columns(backend: str, parameters: str) -> None:
    for seed in range(CASES):
        case = random_case(PARAMETERS[parameters][4], seed, parameters)
        analytic = process_rate(backend, case, case.q, case.w, case.state)[1]
        n_bias = int(case.meta[0])
        assert np.all(analytic[:, 6 : 6 + n_bias] == 0.0)
        _check_blocks(analytic, _numerical_process(backend, case), case.meta)


def test_gravity_gradient_inertia_columns_include_the_torque_term() -> None:
    """Without the gravity-gradient term the inertia columns would be off."""
    case = random_case("gravity_gradient", 0, "inertia_gravity_gradient")
    with_gg = process_rate("python", case, case.q, case.w, case.state)[1][:, 6:]
    plain = replace(case, flags=0, _python_model=None)
    without = process_rate("python", plain, case.q, case.w, case.state)[1][:, 6:]
    assert np.abs(with_gg - without).max() > 1e-6 * np.abs(with_gg).max()


@pytest.mark.parametrize("parameters", [*PARAMETERS, None])
@pytest.mark.parametrize("disturbance", DISTURBANCES)
def test_process_backends_agree(disturbance: str, parameters: str | None) -> None:
    case = random_case(disturbance, 11, parameters)
    expected = process_rate("python", case, case.q, case.w, case.state)
    for backend in ("cpp", "rust"):
        rate, matrix = process_rate(backend, case, case.q, case.w, case.state)
        assert relative_error(rate, expected[0]) < BACKEND_TOLERANCE
        assert relative_error(matrix, expected[1]) < BACKEND_TOLERANCE


# --- Panel switching -------------------------------------------------------


def _switching_case(kind: str, incidence: float) -> Case:
    """One panel with normal +x at ``n . direction = incidence``, attitude identity."""
    case = random_case("drag" if kind == "drag" else "srp", 3)
    direction = np.array([incidence, 0.6, 0.8])
    direction[1:] *= np.sqrt(1.0 - incidence**2)
    one = slice(0, 1)
    case = replace(
        case,
        normals=np.array([[1.0, 0.0, 0.0]]),
        arms=case.arms[one],
        areas=case.areas[one],
        drag_coefficients=case.drag_coefficients[one],
        optical_coefficients=case.optical_coefficients[one],
        q=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    start, end = case.start.copy(), case.end.copy()
    if kind == "drag":
        start[3:6] = end[3:6] = 7.6e3 * direction
    else:
        end[9:12] = start[0:3] + 1.496e11 * direction
    return replace(case, start=start, end=end, _python_model=None)


def _panel_jump(case: Case, kind: str) -> np.ndarray:
    """``J_bus^-1 d(tau)/d(dtheta)`` of the one panel at grazing incidence.

    At ``n . u = 0`` the terms of ``d f / d u`` that vanish with the cosine
    drop out: ``-c u n^T`` is left for drag and
    ``-P A ((a + d) s n^T + (2 d / 3) n n^T)`` for SRP.
    """
    normal, arm = case.normals[0], case.arms[0]
    if kind == "drag":
        u = case.start[3:6].copy()
        d_force = (
            -0.5 * case.end[12] * case.areas[0] * case.drag_coefficients[0] * np.outer(u, normal)
        )
    else:
        delta = case.end[9:12] - case.start[0:3]
        distance = np.linalg.norm(delta)
        u = delta / distance
        pressure = 1361.0 / 299_792_458.0 * (149_597_870_700.0 / distance) ** 2 * case.end[13]
        _, diffuse, absorptive = case.optical_coefficients[0]
        d_force = (
            -pressure
            * case.areas[0]
            * (
                (absorptive + diffuse) * np.outer(u, normal)
                + (2.0 / 3.0) * diffuse * np.outer(normal, normal)
            )
        )
    skew_arm = np.array([[0.0, -arm[2], arm[1]], [arm[2], 0.0, -arm[0]], [-arm[1], arm[0], 0.0]])
    skew_u = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    bus = case.inertia.copy()
    rhs: np.ndarray = skew_arm @ d_force @ skew_u
    return -np.asarray(np.linalg.solve(bus, rhs), dtype=float)


@pytest.mark.parametrize("kind", ["drag", "srp"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_panel_switching(backend: str, kind: str) -> None:
    """At grazing incidence the panel is off; the derivative jumps by the panel's term.

    The torque is continuous across the switch (the panel force vanishes
    with ``n . u``), its derivative is not: on the lit or windward side it
    has the extra ``u n^T`` term. A panel exactly at zero incidence is off,
    as the torque evaluates it, so the formula there is the limit from the
    off side. Each side agrees with the numerical derivative of that
    side's smooth branch away from the switch.
    """
    on_surface = _switching_case(kind, 0.0)
    eps = 1e-9
    off_side = _switching_case(kind, -eps)
    on_side = _switching_case(kind, eps)
    rates = {
        name: process_rate(backend, c, c.q, c.w, c.state)
        for name, c in (("surface", on_surface), ("off", off_side), ("on", on_side))
    }
    jump = _panel_jump(on_surface, kind)
    assert np.abs(jump).max() > 0.0
    # The torque is continuous across the switch.
    scale = np.abs(rates["on"][0]).max()
    assert np.abs(rates["on"][0] - rates["off"][0]).max() < 1e-6 * scale
    # At the surface the panel is off.
    surface = rates["surface"][1][:, :3]
    assert np.abs(surface - rates["off"][1][:, :3]).max() < 1e-6 * np.abs(jump).max()
    error = relative_error(rates["on"][1][:, :3] - rates["off"][1][:, :3], jump)
    assert error < 1e-6
    # Away from the switch each side is the derivative of its smooth branch.
    for incidence in (-0.2, 0.2):
        case = _switching_case(kind, incidence)
        analytic = process_rate(backend, case, case.q, case.w, case.state)[1]
        _check_blocks(analytic, _numerical_process(backend, case), case.meta)


# --- S8: the standalone augmented MEKF prediction --------------------------


@dataclass
class Standalone:
    q: np.ndarray
    w: np.ndarray
    aug_state: np.ndarray
    aug_meta: np.ndarray
    nominal_inertia: np.ndarray
    applied_torque: np.ndarray
    wheel_momentum: np.ndarray
    mag_field_i: np.ndarray

    def arguments(self, q: np.ndarray, w: np.ndarray, aug_state: np.ndarray) -> tuple[Any, ...]:
        return (
            q,
            w,
            aug_state,
            self.aug_meta,
            self.nominal_inertia,
            self.applied_torque,
            self.wheel_momentum,
            self.mag_field_i,
        )


STANDALONE: dict[str, tuple[int, bool, bool, bool, bool]] = {
    # biases, inertia, dipole, torque, field defined
    "bias_and_torque": (3, False, False, True, True),
    "inertia": (0, True, False, False, True),
    "dipole": (0, False, True, False, True),
    "dipole_without_field": (0, False, True, False, False),
    "all": (2, True, True, True, True),
}


def random_standalone(config: str, seed: int) -> Standalone:
    rng = np.random.default_rng(100 + seed)
    n_bias, inertia, dipole, torque, defined = STANDALONE[config]
    meta = _meta(n_bias, inertia, dipole, torque)
    state = rng.normal(size=int(meta[7])) * 0.01
    nominal = np.diag(rng.uniform(0.05, 0.2, 3))
    nominal[0, 1] = nominal[1, 0] = 0.004
    if inertia:
        j = nominal * rng.uniform(0.9, 1.1)
        state[meta[2] : meta[2] + 6] = [j[0, 0], j[1, 1], j[2, 2], j[0, 1], j[0, 2], j[1, 2]]
    if torque:
        state[meta[6] : meta[6] + 3] = rng.normal(size=3) * 1e-5
    return Standalone(
        q=random_quaternion(rng),
        w=rng.normal(size=3) * 0.01,
        aug_state=state,
        aug_meta=meta,
        nominal_inertia=nominal,
        applied_torque=rng.normal(size=3) * 1e-5,
        wheel_momentum=rng.normal(size=3) * 1e-3,
        mag_field_i=rng.normal(size=3) * 3e-5 if defined else np.full(3, np.nan),
    )


def standalone_rate(
    backend: str, case: Standalone, q: np.ndarray, w: np.ndarray, aug: np.ndarray
) -> np.ndarray:
    module = (
        python_module("augmented_attitude_mekf") if backend == "python" else native_module(backend)
    )
    return np.asarray(module.omega_dot(*case.arguments(q, w, aug)), dtype=float)


def standalone_jacobian(backend: str, case: Standalone) -> np.ndarray:
    module = (
        python_module("augmented_attitude_mekf") if backend == "python" else native_module(backend)
    )
    arguments = case.arguments(case.q, case.w, case.aug_state)
    return np.asarray(module.omega_dot_jacobian(*arguments), dtype=float)


@pytest.mark.parametrize("config", STANDALONE)
@pytest.mark.parametrize("backend", BACKENDS)
def test_standalone_augmented_jacobian(backend: str, config: str) -> None:
    for seed in range(CASES):
        case = random_standalone(config, seed)
        analytic = standalone_jacobian(backend, case)
        q, w, aug = case.q, case.w, case.aug_state
        expected = np.hstack(
            [
                left_attitude_jacobian(
                    lambda x, c=case, w=w, a=aug: standalone_rate(backend, c, x, w, a), q
                ),
                jacobian(lambda x, c=case, q=q, a=aug: standalone_rate(backend, c, q, x, a), w),
                jacobian(lambda x, c=case, q=q, w=w: standalone_rate(backend, c, q, w, x), aug),
            ]
        )
        assert np.all(analytic[:, 6 : 6 + int(case.aug_meta[0])] == 0.0)
        if not STANDALONE[config][4]:
            assert np.all(analytic[:, :3] == 0.0)
        _check_blocks(analytic, expected, case.aug_meta)
        reference = standalone_jacobian("python", case)
        assert relative_error(analytic, reference) < BACKEND_TOLERANCE


@pytest.mark.parametrize("backend", BACKENDS)
def test_standalone_prediction_uses_the_jacobian(backend: str) -> None:
    """The predicted covariance is ``Phi P Phi^T`` with the RK4 step's derivative.

    ``Phi``'s rows are those of ``rk4_transition_state`` (issue #882, part 4),
    which chains the formulas checked above through the four RK4 stages.
    """
    case = random_standalone("all", 0)
    n = 6 + case.aug_state.size
    p = np.eye(n) * 1e-4
    dt = 0.5
    psd = np.zeros((3, 3))
    module = (
        python_module("augmented_attitude_mekf") if backend == "python" else native_module(backend)
    )
    _, _, _, predicted = module.predict_augmented(
        case.q,
        case.w,
        case.aug_state,
        p,
        psd,
        np.zeros(case.aug_state.size),
        case.aug_meta,
        case.nominal_inertia,
        case.applied_torque,
        case.wheel_momentum,
        case.mag_field_i,
        dt,
    )
    rows = python_module("augmented_attitude_mekf").rk4_transition_state(
        *case.arguments(case.q, case.w, case.aug_state), dt
    )[2]
    phi = np.eye(n)
    phi[:6] = rows
    expected = phi @ p @ phi.T
    assert relative_error(np.asarray(predicted), expected) < 1e-12


def test_left_error_convention() -> None:
    """The attitude columns are in ``q_true = Exp(dtheta) q``, not the right error."""
    case = random_standalone("dipole", 0)
    analytic = standalone_jacobian("python", case)[:, :3]
    q, w, aug = case.q, case.w, case.aug_state
    right = jacobian(
        lambda e: standalone_rate(
            "python", case, quaternion_multiply(q, quaternion_exp(e)), w, aug
        ),
        np.zeros(3),
    )
    assert relative_error(analytic, right) > 1e-3
