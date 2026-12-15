"""The low-level UKF predictors must reject a non-finite state covariance.

These entry points also take covariances from a previous step, after the
constructor has already validated the prior. A NaN cannot be interpreted
as zero uncertainty or replaced by an arbitrary diagonal factor.
"""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("dt", [0.0, 0.25])
@pytest.mark.parametrize(
    "index, value", [((0, 0), np.nan), ((0, 1), np.nan), ((3, 3), np.inf)]
)
@pytest.mark.parametrize(
    "kind", ["ukf", "srukf", "batched_ukf", "augmented_ukf", "augmented_srukf"]
)
def test_nonfinite_covariance_rejected(
    adcs_api: ModuleType, kind: str, index: tuple[int, int], value: float, dt: float
) -> None:
    root = f"{adcs_api.__name__}.estimator.attitude_estimator"
    backend = adcs_api.__name__.split(".")[2]
    rate = np.zeros(3)
    psd = np.eye(3) * 1e-8
    if kind.startswith("augmented_"):
        api = import_module(root)
        estimator = (
            api.AugmentedAttitudeUKF
            if kind == "augmented_ukf"
            else api.AugmentedAttitudeSRUKF
        )
        prior = estimator(
            IDENTITY,
            rate,
            np.eye(9),
            psd,
            estimate_external_torque=True,
            external_torque_psd=1e-9,
            inertia=np.eye(3),
        )
        aug, aug_psd, meta, _, inertia = prior.build_augmented_config()
        predict = getattr(api, f"predict_{kind}")
        p = np.eye(9)
        args = (
            IDENTITY,
            rate,
            aug,
            p,
            psd,
            aug_psd,
            meta,
            inertia,
            np.zeros(3),
            np.zeros(3),
            np.full(3, np.nan),
            dt,
        )
    else:
        if backend == "python":
            module = "batched_ukf" if kind == "batched_ukf" else f"sequential_{kind}"
            predict = import_module(f"{root}.attitude_{module}").predict
        else:
            api = import_module(
                f"{root}._attitude_estimator" if backend == "cpp" else root
            )
            predict = getattr(api, f"{kind}_predict")
        p = np.eye(6)
        args = (IDENTITY, rate, p, psd, dt)

    p[index] = p[index[::-1]] = value
    with pytest.raises(ValueError, match="covariance.*finite"):
        predict(*args)
