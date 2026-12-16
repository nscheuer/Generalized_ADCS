"""Direct attitude prediction must reject bad steps even outside the solver."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest


def _check_steps(predict, state, parameters):
    args = (*state, *parameters)
    before = [a.copy() for a in args]
    for dt in (np.nan, np.inf, -np.inf, -0.1):
        with pytest.raises(ValueError, match="dt"):
            predict(*args, dt)
        for a, original in zip(args, before):
            np.testing.assert_array_equal(a, original)

    unchanged = predict(*args, 0.0)
    assert len(unchanged) == len(state)
    for actual, expected in zip(unchanged, state):
        np.testing.assert_allclose(actual, expected, atol=1e-14)
    propagated = predict(*args, 0.25)
    assert all(np.isfinite(a).all() for a in propagated)
    assert not np.allclose(propagated[0], state[0])


@pytest.mark.parametrize(
    "kind, native_name",
    [
        ("mekf", "predict"),
        ("ekf", "ekf_predict"),
        ("sequential_ukf", "ukf_predict"),
        ("sequential_srukf", "srukf_predict"),
        ("batched_ukf", "batched_ukf_predict"),
    ],
)
def test_plain_prediction_steps(adcs_api: ModuleType, kind: str, native_name: str) -> None:
    root = f"{adcs_api.__name__}.estimator.attitude_estimator"
    backend = adcs_api.__name__.split(".")[2]
    if backend == "python":
        predict = import_module(f"{root}.attitude_{kind}").predict
    else:
        api = import_module(f"{root}._attitude_estimator" if backend == "cpp" else root)
        predict = getattr(api, native_name)

    q = np.array([1.0, 0.0, 0.0, 0.0])
    w = np.array([0.1, 0.0, 0.0])
    p = 1e-6 * np.eye(7 if kind == "ekf" else 6)
    if kind == "ekf":
        p[0, 0] = 0.0  # Unit quaternion has no radial uncertainty.
    _check_steps(predict, (q, w, p), (np.zeros((3, 3)),))


@pytest.mark.parametrize(
    "native_name", ["predict_augmented", "predict_augmented_ukf", "predict_augmented_srukf"]
)
def test_augmented_prediction_steps(adcs_api: ModuleType, native_name: str) -> None:
    api = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    prior = api.AugmentedAttitudeMEKF(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.1, 0.0, 0.0]),
        1e-6 * np.eye(9),
        0.0,
        estimate_external_torque=True,
        inertia=np.eye(3),
    )
    q, w, p, psd = prior.prepare()
    aug, aug_psd, meta, _, inertia = prior.build_augmented_config()
    parameters = (psd, aug_psd, meta, inertia, np.zeros(3), np.zeros(3), np.zeros(3))
    _check_steps(getattr(api, native_name), (q, w, aug, p), parameters)
