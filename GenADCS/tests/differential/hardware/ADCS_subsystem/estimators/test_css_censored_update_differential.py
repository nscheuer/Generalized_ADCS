"""The three backends give the same clipped coarse Sun sensor update."""

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.css_censored_update_reference import (
    BACKENDS,
    FILTERS,
    LINEAR_NOISE,
    LINEAR_SIGMA,
    _package_step,
    linear_update,
)


@pytest.mark.parametrize("kind", FILTERS)
def test_backends_agree_next_to_the_edge(kind: str) -> None:
    """One tick with the estimate 0.5 sigma in the dark and a biased sensor.

    The unscented filters agree to rounding. The EKF and MEKF take a finite
    difference with a 1e-7 step, whose rounding differs between backends at
    about 1e-9 of the Jacobian.
    """
    results = []
    for backend in BACKENDS:
        step = _package_step(backend, kind, noise_std=LINEAR_NOISE, bias=2e-4)
        results.append(linear_update(step, 0.5 * np.pi + 0.5 * LINEAR_SIGMA, 0.004))
    tolerance = 1e-7 if kind in ("mekf", "ekf") else 1e-12
    for shift, covariance in results[1:]:
        np.testing.assert_allclose(shift, results[0][0], rtol=0.0, atol=tolerance * LINEAR_SIGMA)
        np.testing.assert_allclose(
            covariance, results[0][1], rtol=0.0, atol=tolerance * LINEAR_SIGMA**2
        )
