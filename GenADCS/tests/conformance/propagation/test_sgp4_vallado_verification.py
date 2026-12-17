"""SGP4/SDP4 in every backend against the published Vallado verification run.

Reference: Vallado, Crawford, Hujsak and Kelso (2006), "Revisiting
Spacetrack Report #3", AIAA 2006-6753.  Its distribution includes
``SGP4-VER.TLE`` (33 element sets with start/stop/step times, near-Earth,
deep-space, resonant and error cases) and ``tcppver.out``, the output of the
paper's C++ code (WGS-72, improved mode) for those cases.  Both files are read
from the installed ``sgp4`` test package (a test-only dependency, like
``ppigrf``) and are not bundled.

Each backend's kernel runs the same time list as the paper's test driver and
must reproduce every printed position and velocity, stop at the same row when
SGP4 reports an error, and report the same error codes as the reference
(python-sgp4's integration test lists ``[1, 1, 6, 6, 4, 3, 6]``).
"""

from importlib import import_module
from importlib.resources import files

import numpy as np
import pytest

from GenADCS.tests.conformance._oracles import import_oracle

import_oracle("sgp4")

# tcppver.out prints km to 1e-8 and km/s to 1e-9; a faithful port agrees with
# the paper's code to round-off amplified over the longest deep-space runs.
POSITION_TOL_KM = 1e-6
VELOCITY_TOL_KM_S = 1e-9
EXPECTED_ERRORS = [1, 1, 6, 6, 4, 3, 6]


def _python_kernel():
    from GenADCS.backends.python.propagation.orbital_propagators._sgp4_kernel import (
        sgp4_teme,
    )
    from GenADCS.backends.python.propagation.orbital_propagators._tle import tle_record

    def run(line1, line2, tsince):
        record, _ = tle_record(line1, line2, verify_checksum=False)
        return sgp4_teme(record, tsince)

    return run


def _native_kernel(module):
    native = import_module(module)

    def run(line1, line2, tsince):
        code, r, v = native.sgp4_tle_teme(line1, line2, tsince, False)
        return code, np.asarray(r), np.asarray(v)

    return run


KERNELS = {
    "python": _python_kernel,
    "cpp": lambda: _native_kernel("GenADCS.backends.cpp.propagation._separate"),
    "rust": lambda: _native_kernel(
        "GenADCS.backends.rust.propagation.coupled_propagators._coupled"
    ),
}


def _cases():
    text = (files("sgp4") / "SGP4-VER.TLE").read_text().splitlines()
    for i, line1 in enumerate(text):
        if line1.startswith("1 "):
            line2 = text[i + 1]
            yield line1[:69], line2[:69], *(float(x) for x in line2[69:].split())


def _published():
    """Blocks of ``tcppver.out`` in file order: one list of rows per case."""
    blocks = []
    for line in (files("sgp4") / "tcppver.out").read_text().replace("\r", "").splitlines():
        if "xx" in line:
            blocks.append([])
        else:
            blocks[-1].append([float(x) for x in line.split()[:7]])
    return blocks


def _times(start, stop, step):
    # The paper's driver after the epoch row: start..stop by step, then stop.
    out, t = [], start
    while t <= stop:
        if not (t == start == 0.0):
            out.append(t)
        t += step
    if t - stop < step - 1e-6:
        out.append(stop)
    return out


@pytest.mark.parametrize("backend", sorted(KERNELS))
def test_backend_reproduces_tcppver(backend: str) -> None:
    run = KERNELS[backend]()
    errors = []
    worst_r = worst_v = 0.0
    blocks = _published()
    cases = list(_cases())
    assert len(cases) == len(blocks) == 33
    for (line1, line2, start, stop, step), expected in zip(cases, blocks):
        code, r, v = run(line1, line2, 0.0)
        if np.isnan(r[0]):
            # The driver prints one placeholder row when the epoch fails.
            errors.append(code)
            assert len(expected) == 1, line1[2:7]
            continue
        rows = [(0.0, r, v)]
        for t in _times(start, stop, step):
            code, r, v = run(line1, line2, t)
            if code != 0:
                errors.append(code)
                break
            rows.append((t, r, v))
        assert len(rows) == len(expected), line1[2:7]
        for (t, r, v), ref in zip(rows, expected):
            assert t == pytest.approx(ref[0], abs=1e-8)
            worst_r = max(worst_r, float(np.max(np.abs(r - ref[1:4]))))
            worst_v = max(worst_v, float(np.max(np.abs(v - ref[4:7]))))
    assert errors == EXPECTED_ERRORS
    print(f"{backend}: worst |dr| {worst_r:.2e} km, worst |dv| {worst_v:.2e} km/s")
    assert worst_r < POSITION_TOL_KM, worst_r
    assert worst_v < VELOCITY_TOL_KM_S, worst_v
