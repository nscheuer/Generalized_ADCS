"""Array conversion of the compiled row selection behind ``simulate``."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

_MODULES = {
    "cpp": "GenADCS.backends.cpp.propagation._separate",
    "rust": "GenADCS.backends.rust._simulate",
}


@pytest.fixture(params=("cpp", "rust"))
def recorded_rows(request: pytest.FixtureRequest) -> Any:
    return import_module(_MODULES[request.param]).recorded_rows


def test_recorded_rows_takes_float64_arrays_and_returns_row_indices(
    recorded_rows: Any,
) -> None:
    # Steps 0..6 of dt = 0.5 s: every second step is rows 0, 2, 4, 6.
    times = np.arange(7) * 0.5
    rows = recorded_rows(times, 0.5, 2)
    assert isinstance(rows, np.ndarray)
    assert rows.ndim == 1 and np.issubdtype(rows.dtype, np.integer)
    np.testing.assert_array_equal(rows, [0, 2, 4, 6])
    np.testing.assert_array_equal(times[rows], [0.0, 1.0, 2.0, 3.0])
    # A strided view holds steps 0, 2, 4, 6: every fourth step is its rows 0, 2.
    np.testing.assert_array_equal(recorded_rows(times[::2], 0.5, 4), [0, 2])


@pytest.mark.parametrize(("dt", "every"), [(0.0, 1), (np.nan, 1), (0.1, 0)])
def test_recorded_rows_rejects_an_invalid_step_or_interval(
    recorded_rows: Any, dt: float, every: int
) -> None:
    with pytest.raises(ValueError):
        recorded_rows(np.zeros(1), dt, every)
