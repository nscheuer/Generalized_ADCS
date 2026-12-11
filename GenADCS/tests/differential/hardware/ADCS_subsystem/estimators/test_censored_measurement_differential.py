"""The three backends' censored-measurement kernels agree with the exact values.

The expected values are the kernels' formulas evaluated exactly (60-digit
mpmath, by generate_censored_measurement_reference.py next to this file), not
one backend's output. The backends round differently: the C library ``exp``
and ``erfc`` used by Python and C++ differ between platforms, and Rust has its
own ``erfc``. Where a formula cancels, those differences grow. The variance of
a Gaussian clipped 11.5 standard deviations into its tail, for example, is
1e-32 from terms of 1e-28, and Rust and Python on Windows differ in it by
1.2e-12 relative. A fixed tolerance between two backends is therefore either
too loose for most outputs or too tight for a few.

Each output is instead allowed ``OP_ERROR * kappa`` relative error, where
``kappa`` (from the generator) is its condition number with respect to a
relative error in each rounded operation: to first order, the bound for a
backend whose every operation is accurate to ``OP_ERROR``.
"""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.tests.differential.hardware.ADCS_subsystem.estimators.censored_measurement_reference import (
    MOMENTS,
    TERMS,
    UPDATES,
)

BASE = "GenADCS.backends.{}.hardware.ADCS_subsystem.estimator.attitude_estimator"
EPS = 2.0**-52
# Basic arithmetic is within EPS / 2; the Rust erfc and the macOS C library
# erfc are within 3.75 EPS of mpmath (360 000 points, see the Rust erfc). 8 EPS
# leaves room for C libraries that were not measured.
OP_ERROR = 8.0 * EPS
TABLES = {
    "censored_gaussian_moments": MOMENTS,
    "censored_measurement_terms": TERMS,
    "censored_measurement_update": UPDATES,
}


def _kernels(backend: str):
    if backend == "python":
        return import_module(BASE.format("python") + ".censored_measurement")
    return import_module(BASE.format(backend))


@pytest.mark.parametrize("kernel", sorted(TABLES))
@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_censored_kernels_match_the_exact_values(backend: str, kernel: str) -> None:
    function = getattr(_kernels(backend), kernel)
    for case, expected, kappa in TABLES[kernel]:
        value = np.asarray(function(*case), dtype=float)
        expected = np.asarray(expected)
        # EPS for the rounding of the expected value itself.
        tolerance = (OP_ERROR * np.asarray(kappa) + EPS) * np.abs(expected)
        ok = (value == expected) | (np.abs(value - expected) <= tolerance)
        assert ok.all(), (
            f"{kernel}{case}: {value.tolist()} != {list(expected)}, "
            f"relative error {(np.abs(value - expected) / np.abs(expected)).tolist()}, "
            f"kappa {list(kappa)}"
        )
