from typing import Any

import numpy as np
import pytest


def make_state(backend: Any) -> Any:
    return backend.State(
        backend.AttitudeState([2, 0, 0, 0], [0.1, 0.2, 0.3]),
        backend.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
        backend.InternalState([1.25, -0.5]),
    )


def test_record_layout_and_values(state_backend: Any) -> None:
    record = make_state(state_backend).to_record()
    assert record.shape == (1,)
    assert record.dtype.names == (
        "quaternion",
        "rates",
        "position",
        "velocity",
        "momentum",
    )
    for field, expected in (
        ("quaternion", [1, 0, 0, 0]),
        ("rates", [0.1, 0.2, 0.3]),
        ("position", [7e6, 0, 0]),
        ("velocity", [0, 7500, 0]),
        ("momentum", [1.25, -0.5]),
    ):
        assert record.dtype[field].subdtype[0] == np.dtype(np.float64)
        np.testing.assert_allclose(record[field][0], expected)


def test_record_roundtrip_and_wheel_count(state_backend: Any) -> None:
    state = make_state(state_backend)
    record = state.to_record(wheel_count=2)
    rebuilt = state_backend.State.from_record(record, 2451545.0)
    np.testing.assert_allclose(rebuilt.to_record()["momentum"], record["momentum"])
    with pytest.raises(ValueError):
        state.to_record(wheel_count=1)
    with pytest.raises(ValueError):
        state.to_record(wheel_count=-1)


def test_default_internal_and_keplerian_record(state_backend: Any) -> None:
    attitude = state_backend.AttitudeState([1, 0, 0, 0], [0, 0, 0])
    cartesian = state_backend.OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], 1.0)
    assert (
        np.asarray(
            state_backend.State(attitude, cartesian).internal.wheel_momentum
        ).size
        == 0
    )
    keplerian = state_backend.OrbitalState.from_keplerian(7e6, 0, 0, 0, 0, 0, 1.0)
    record = state_backend.State(attitude, keplerian).to_record()
    # Circular equatorial orbit at nu = 0: r = a x, v = sqrt(mu / a) y.
    np.testing.assert_allclose(np.ravel(record["position"]), [7e6, 0, 0], atol=1e-6)
    np.testing.assert_allclose(
        np.ravel(record["velocity"]), [0, (3.986004415e14 / 7e6) ** 0.5, 0], rtol=0.0, atol=1e-9
    )


@pytest.mark.parametrize("wheel_count", [0, 1, 3])
def test_scalar_and_array_records_preserve_fields(state_backend: Any, wheel_count: int) -> None:
    base = make_state(state_backend)
    momenta = np.array([0.002, -0.004, 0.001])[:wheel_count]
    state = state_backend.State(base.attitude, base.orbit, state_backend.InternalState(momenta))
    records = state.to_record(wheel_count=wheel_count)
    for record in (records, records[0]):
        rebuilt = state_backend.State.from_record(record, 2451545.0)
        assert rebuilt.orbit.julian_date == 2451545.0
        np.testing.assert_array_equal(rebuilt.internal.wheel_momentum, momenta)
        np.testing.assert_array_equal(rebuilt.to_record(), records)


@pytest.mark.parametrize("kind", ["InternalState", "WheelMomentumState"])
def test_wheel_momentum_edits_reach_the_initial_state(state_backend: Any, kind: str) -> None:
    initial = np.array([0.01, 0.02, 0.03])
    internal = getattr(state_backend, kind)(wheel_momentum=initial)
    state = state_backend.State(
        state_backend.AttitudeState([1, 0, 0, 0], [0, 0, 0]),
        state_backend.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2451545.0),
        internal,
    )
    initial[0] = 0.09
    assert not state.internal.wheel_momentum.flags.writeable
    with pytest.raises(ValueError):
        state.internal.wheel_momentum[0] = 0.08
    np.testing.assert_array_equal(state.to_record()["momentum"][0], [0.01, 0.02, 0.03])

    updated = state.internal.wheel_momentum.copy()
    updated[0] = 0.08
    state.internal.wheel_momentum = updated
    updated[0] = 0.07
    for invalid in ([[1, 2, 3]], [0, np.inf, 0], [0, 0, np.nan], 1.0):
        with pytest.raises(ValueError, match="wheel_momentum"):
            state.internal.wheel_momentum = invalid
    assert not np.asarray(state.internal.wheel_momentum).flags.writeable
    np.testing.assert_array_equal(state.to_record()["momentum"][0], [0.08, 0.02, 0.03])
