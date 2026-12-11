"""The three backends give the same no-reading update for the fine sensors.

The moment kernels are compared with their formulas evaluated exactly
(60-digit mpmath, by generate_fine_sensor_no_reading_reference.py next to this
file), within ``OP_ERROR * kappa`` relative error per output, as in
test_censored_measurement_differential.py: the backends' ``exp`` and ``erfc``
differ in their last bits between platforms, and just below the switch to the
continued fraction (3 standard deviations) the hazard formula cancels, so a
fixed tolerance between two backends failed on Windows (1.1e-13 against
1e-13; kappa 3870 there).
"""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.tests.differential.hardware.ADCS_subsystem.estimators.fine_sensor_no_reading_moments_reference import (
    NON_DETECTION,
    TRUNCATED,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.fine_sensor_no_reading_reference import (
    BACKENDS,
    FILTERS,
    HALF,
    attitude_with_target,
    package_step,
    silent_update,
)

EPS = 2.0**-52
# Every rounded operation within 8 EPS, as in test_censored_measurement_differential.py.
OP_ERROR = 8.0 * EPS
TABLES = {"truncated_gaussian_moments": TRUNCATED, "non_detection_moments": NON_DETECTION}


def _kernels(backend: str, name: str):
    base = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    module = {"python": f"{base}.censored_measurement", "cpp": f"{base}._attitude_estimator"}.get(
        backend, base
    )
    return getattr(import_module(module), name)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(TABLES))
def test_moment_kernels_match_the_exact_values(name: str, backend: str) -> None:
    function = _kernels(backend, name)
    for case, expected, kappa in TABLES[name]:
        value = np.asarray(function(*case), dtype=float)
        expected = np.asarray(expected)
        # EPS for the rounding of the expected value itself.
        tolerance = (OP_ERROR * np.asarray(kappa) + EPS) * np.abs(expected)
        ok = (value == expected) | (np.abs(value - expected) <= tolerance)
        assert ok.all(), (
            f"{name}{case}: {value.tolist()} != {list(expected)}, kappa {list(kappa)}"
        )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize(
    "sigma, inside, azimuth",
    [(0.05, 1.0, 0.4), (0.2, 2.0, np.pi / 4), (0.05, 12.0, 0.4), (0.3, 0.5, 2.0), (0.05, -3.0, 0.1)],
)
def test_backends_agree_on_one_update(kind: str, sigma: float, inside: float, azimuth: float) -> None:
    q = attitude_with_target(HALF - inside * sigma, azimuth)
    results = [silent_update(package_step(backend, kind), q, sigma) for backend in BACKENDS]
    for q1, w1, p1 in results[1:]:
        np.testing.assert_allclose(q1, results[0][0], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(w1, results[0][1], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(p1, results[0][2], rtol=0.0, atol=1e-12 * sigma**2)
