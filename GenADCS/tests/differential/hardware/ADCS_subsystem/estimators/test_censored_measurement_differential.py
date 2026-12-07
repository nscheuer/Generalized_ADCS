"""The three backends' censored-measurement kernels agree to rounding.

Python and C++ use the C library ``erfc``; Rust uses its own rational
approximation, so this is also a check of that function.
"""

from importlib import import_module
from math import inf

import numpy as np
import pytest

BASE = "GenADCS.backends.{}.hardware.ADCS_subsystem.estimator.attitude_estimator"


def _kernels(backend: str):
    if backend == "python":
        return import_module(BASE.format("python") + ".censored_measurement")
    return import_module(BASE.format(backend))


MOMENT_CASES = [
    (0.0, 1.0, 0.0, inf),
    (0.4, 0.25, 0.0, 0.9),
    (-3.0, 1.0, 0.0, 2.5),
    (0.7, 0.04, 0.1, 0.9),
    (14.0, 1.0, 0.0, 2.5),
    (-12.0, 1.0, 0.0, 2.5),
    (0.3, 0.04, -inf, inf),
    (1.0, 0.0, 0.0, 2.0),
]

# (mean, variance, noise variance, lower, floor, ceiling)
TERM_CASES = [
    (0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5),
    (0.0, 2.5e-3, 4e-6, 0.0, 0.0, 2.5),
    (-0.03, 2.5e-3, 4e-6, 2e-3, 0.0, 2.5),
    (0.01, 4e-6, 2.5e-3, -1e-3, 0.0, 2.5),
    (2.49, 1e-4, 1e-6, 0.0, 0.0, 2.5),
    (0.88, 0.04, 1e-4, 0.0, 0.0, 0.9),
    (-2.0, 2.5e-3, 4e-6, 0.0, 0.0, 2.5),
    (0.1, 1e-4, 1e-6, -inf, -0.2, 0.2),
    (1e-5, 1e-10, 6.25e-10, 0.0, 0.0, 2.5),
]

# (reading, mean, variance, noise variance, lower, floor, ceiling, least, greatest)
UPDATE_CASES = [
    (0.52, 0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.005, -0.0025, 2.5e-5, 6.25e-8, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.3, -0.05, 2.5e-3, 2.5e-5, 0.0, 0.0, 2.5, -1.0, 1.0),
    (0.8, 0.92, 4e-4, 2.5e-5, 0.0, 0.0, 0.9, -1.0, 1.0),
    (0.899, 0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9, -1.0, 1.0),
    (0.0, 0.4, 100.0, 0.01, -inf, 0.0, 0.9, -0.6, 1.1),
    (0.02, 0.7, 3.0, 2.5e-5, 2e-3, 0.0, 1.0, -0.998, 1.002),
    (0.4, -0.3, 0.5, 4e-6, 0.0, 0.0, 2.5, -inf, inf),
]


@pytest.mark.parametrize("backend", ["cpp", "rust"])
def test_censored_kernels_match_the_python_reference(backend: str) -> None:
    reference, native = _kernels("python"), _kernels(backend)
    for case in MOMENT_CASES:
        np.testing.assert_allclose(
            native.censored_gaussian_moments(*case),
            reference.censored_gaussian_moments(*case),
            rtol=1e-12,
            atol=1e-300,
        )
    for case in TERM_CASES:
        np.testing.assert_allclose(
            native.censored_measurement_terms(*case),
            reference.censored_measurement_terms(*case),
            rtol=1e-12,
            atol=1e-300,
        )
    for case in UPDATE_CASES:
        np.testing.assert_allclose(
            native.censored_measurement_update(*case),
            reference.censored_measurement_update(*case),
            rtol=1e-12,
            atol=1e-300,
        )
