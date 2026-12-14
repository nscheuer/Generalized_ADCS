"""Conformance: plain filters propagate with the dynamics model on every backend.

Expected values are analytic, not another backend's output:

* With no sensors the estimate is only predicted. On a torque-free
  axisymmetric body the dynamics model must reproduce the closed-form
  nutation of the body rate and keep the inertial angular momentum of the
  estimate constant; ``propagation="constant_rate"`` must keep the rate fixed
  and rotate the attitude by ``Exp(-w0 t)``.
* ``propagation="constant_rate"`` reproduces, bit for bit, the arrays each
  backend produced on the 3_0 playground before the dynamics model existed
  (``data/constant_rate_11f37d8d.npz``; see ``_plain_propagation_scenarios``).
  Bit identity only holds on the platform the file was recorded on
  (``recorded_on``): libm, BLAS and SIMD code paths differ between platforms,
  and on Linux x86-64 the same run differs from the macOS arm64 recording by
  up to ~1e-12. Elsewhere the arrays must agree to ``CROSS_PLATFORM_ATOL``.
"""

import platform
from pathlib import Path

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)

from ._plain_propagation_scenarios import (
    BACKENDS,
    IDENTITY,
    KIND_NAMES,
    estimator,
    orbit,
    regression_run,
)

IT, I3 = 0.10, 0.05
W0 = np.array([0.03, -0.01, 0.04])
DT, EVERY, TF = 0.25, 4, 200.0
FIXTURE = Path(__file__).parent / "data" / "constant_rate_11f37d8d.npz"
# Floating-point noise between platforms stays near 1e-12 over this 100 s run
# (largest seen: 1.0e-12, EKF attitude, Linux x86-64 vs macOS arm64). The
# dynamics model moves the same arrays by 2.9e-5 (attitude) and 7.6e-5 rad/s
# (rate) in every backend and filter, so 1e-9 still tells the models apart.
CROSS_PLATFORM_ATOL = 1e-9


def _predict_only(backend: str, kind: str, propagation: str) -> dict[str, np.ndarray]:
    # A tiny covariance keeps the unscented mean equal to the propagated mean
    # to well below the tolerances; the sigma spread shifts it by O(P).
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([IT, IT, I3]), []),
        ADCSSubsystem(
            sensors=[],
            estimator=estimator(kind, IDENTITY, W0, 1e-14, 1e-20, propagation=propagation),
            N=EVERY,
        ),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, W0), orbit()),
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=EVERY, estimated_attitude=True, estimated_rate=True),
        seed=1,
    )
    fields = next(iter(result.satellites.values())).fields
    return {
        "attitude": np.asarray(fields["estimated_attitude"]),
        "rate": np.asarray(fields["estimated_rate"]),
    }


def _body_from_inertial(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


@pytest.mark.parametrize("kind", KIND_NAMES)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_dynamics_prediction_follows_torque_free_nutation(backend: str, kind: str) -> None:
    out = _predict_only(backend, kind, "dynamics")
    t = np.arange(out["rate"].shape[0]) * DT * EVERY
    lam = (I3 - IT) / IT * W0[2]
    expected = np.column_stack(
        [
            W0[0] * np.cos(lam * t) - W0[1] * np.sin(lam * t),
            W0[0] * np.sin(lam * t) + W0[1] * np.cos(lam * t),
            np.full_like(t, W0[2]),
        ]
    )
    np.testing.assert_allclose(out["rate"], expected, rtol=0, atol=1e-9)
    inertia = np.diag([IT, IT, I3])
    h0 = inertia @ W0
    for q, w in zip(out["attitude"], out["rate"]):
        np.testing.assert_allclose(
            _body_from_inertial(q).T @ (inertia @ w), h0, rtol=0, atol=1e-10
        )


@pytest.mark.parametrize("kind", KIND_NAMES)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_constant_rate_prediction_keeps_the_rate(backend: str, kind: str) -> None:
    out = _predict_only(backend, kind, "constant_rate")
    t = np.arange(out["rate"].shape[0]) * DT * EVERY
    np.testing.assert_allclose(out["rate"], np.tile(W0, (t.size, 1)), rtol=0, atol=1e-12)
    rate, axis = np.linalg.norm(W0), W0 / np.linalg.norm(W0)
    for q, tk in zip(out["attitude"], t):
        s = np.sin(0.5 * rate * tk)
        expected = np.array([np.cos(0.5 * rate * tk), *(-s * axis)])
        sign = -1.0 if np.dot(q, expected) < 0 else 1.0
        np.testing.assert_allclose(q, sign * expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", KIND_NAMES)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_constant_rate_option_is_bit_identical_to_the_playground(backend: str, kind: str) -> None:
    stored = np.load(FIXTURE)
    out = regression_run(backend, kind, propagation="constant_rate")
    same_platform = str(stored["recorded_on"]) == f"{platform.system()}-{platform.machine()}"
    for name in ("attitude", "rate"):
        expected = stored[f"{backend}/{kind}/{name}"]
        if same_platform:
            np.testing.assert_array_equal(out[name], expected)
        else:
            np.testing.assert_allclose(out[name], expected, rtol=0, atol=CROSS_PLATFORM_ATOL)
