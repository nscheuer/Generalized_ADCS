"""SGP4/TLE bindings of the C++ and Rust extensions: conversion and errors.

Expected values are the published TLE fields and hand values, never another
backend.
"""

import math
from importlib import import_module

import numpy as np
import pytest

from GenADCS.tests.conformance.propagation.sgp4_reference import TEME_CASES

NATIVE = {
    "cpp": "GenADCS.backends.cpp.propagation._separate",
    "rust": "GenADCS.backends.rust.propagation.coupled_propagators._coupled",
}
STATE = {"cpp": "GenADCS.backends.cpp.state", "rust": "GenADCS.backends.rust.state"}
WRAPPER = {
    "cpp": "GenADCS.backends.cpp.propagation",
    "rust": "GenADCS.backends.rust.propagation",
}
LINE1, LINE2, _ = TEME_CASES[0]  # 00005
BAD1, BAD2, _ = TEME_CASES[10]  # 33334: SGP4 error 3 at epoch, bad line-1 checksum


@pytest.fixture(params=sorted(NATIVE))
def backend(request):
    return request.param


def test_native_propagator_constructor(backend: str) -> None:
    native = import_module(NATIVE[backend])
    prop = native.SGP4OrbitPropagator(30.0, LINE1, LINE2)
    assert prop.dt == 30.0
    assert prop.epoch_jd == pytest.approx(2451543.5 + 179.78495062, abs=1e-9)
    with pytest.raises(ValueError, match="dt"):
        native.SGP4OrbitPropagator(0.0, LINE1, LINE2)
    with pytest.raises(ValueError, match="checksum"):
        native.SGP4OrbitPropagator(30.0, BAD1, BAD2)
    with pytest.raises(ValueError, match="column layout"):
        native.SGP4OrbitPropagator(30.0, LINE1[:40], LINE2)


def test_parse_tle_dictionary(backend: str) -> None:
    parsed = import_module(NATIVE[backend]).parse_tle(LINE1, LINE2)
    assert parsed["satnum"] == 5 and parsed["classification"] == "U"
    assert parsed["inclo"] == pytest.approx(math.radians(34.2682), abs=1e-15)
    assert parsed["nodeo"] == pytest.approx(math.radians(348.7242), abs=1e-15)
    assert parsed["ecco"] == pytest.approx(0.1859667, abs=1e-15)
    assert parsed["bstar"] == pytest.approx(0.28098e-4, abs=1e-18)
    assert parsed["no_kozai"] == pytest.approx(10.82419157 * 2 * math.pi / 1440, abs=1e-15)


def test_strings_and_vectors_convert(backend: str) -> None:
    native = import_module(NATIVE[backend])
    assert native.tle_checksum(LINE1) == 3
    assert native.tle_bstar_field(0.28098e-4) == " 28098-4"
    code, r, v = native.sgp4_tle_teme(LINE1, LINE2, 0.0)
    assert code == 0 and len(r) == len(v) == 3
    np.testing.assert_allclose(r, TEME_CASES[0][2][0][2], rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="classification"):
        native.format_tle(2451545.0, 0.1, 0.2, 0.01, 0.3, 0.4, 15.0, classification="UU")
    with pytest.raises(ValueError, match="satellite_number"):
        native.format_tle(2451545.0, 0.1, 0.2, 0.01, 0.3, 0.4, 15.0, satellite_number=100000)
    with pytest.raises(ValueError, match="mass"):
        native.average_bstar([0.01], [2.2], 0.0)


def test_orbital_state_from_tle_and_to_tle(backend: str) -> None:
    OrbitalState = import_module(STATE[backend]).OrbitalState
    orbit = OrbitalState.from_tle(LINE1, LINE2)
    assert orbit.julian_date == pytest.approx(2451543.5 + 179.78495062, abs=1e-9)
    assert np.asarray(orbit.position).shape == (3,)
    line1, line2 = orbit.to_tle(satellite_number=5)
    assert line1.startswith("1 00005U 00000A   00179.78495062")
    assert len(line1) == len(line2) == 69
    with pytest.raises(ValueError, match="checksum"):
        OrbitalState.from_tle(BAD1, BAD2)
    with pytest.raises(ValueError, match="classification"):
        orbit.to_tle(classification="X")


def test_cpp_state_roundtrip_preserves_sgp4_step_time() -> None:
    from GenADCS import AttitudeState, DynamicsConfig, Environment, OrbitalState, State
    from GenADCS.backends.cpp.propagation import SGP4OrbitalPropagator
    from GenADCS.backends.cpp.state import State as CppState

    start = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        OrbitalState.from_tle(LINE1, LINE2),
    )
    env, dynamics = Environment(), DynamicsConfig()
    prop = SGP4OrbitalPropagator(1e-5, (LINE1, LINE2))
    first = prop.step(start, env, dynamics)
    native = CppState.from_python(first)
    for state in (native, native.to_python()):
        second = prop.step(state, env, dynamics)
        # Both 10 us steps fit within the same rounded Julian date. The TEME
        # displacement is from sgp4 2.27 Satrec.sgp4_tsince at 0 and 20 us.
        assert second.orbit.julian_date == start.orbit.julian_date
        distance = np.linalg.norm(second.orbit.position - start.orbit.position)
        assert distance == pytest.approx(0.161471671, rel=0, abs=1e-6)


def test_wrapper_contract(backend: str) -> None:
    module = import_module(WRAPPER[backend])
    with pytest.raises(ValueError, match="dt"):
        module.SGP4OrbitalPropagator(-1.0)
    with pytest.raises(ValueError, match="bstar applies only"):
        module.SGP4OrbitalPropagator(10.0, (LINE1, LINE2), bstar=1e-4)
    prop = module.SGP4OrbitalPropagator(10.0, (LINE1, LINE2))
    assert prop.tle == (LINE1, LINE2)
    assert prop.bstar == pytest.approx(0.28098e-4, abs=1e-18)
    assert prop.fit_residual_m is None and prop.fit_passes is None
    assert module.average_bstar(np.full(6, 0.01), np.full(6, 2.2), 1.0) == pytest.approx(
        0.002589941475, abs=1e-15
    )
