"""Explicit C++ replay of a saved GNSS receiver checks the six bias values."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.shared.simulationresult.configuration import codecs, satellite_codec


def _run(backend: str, bias: np.ndarray) -> g.SimulationResult:
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.1 * np.eye(3)),
        adcs=g.ADCSSubsystem(sensors=[g.GNSS(np.eye(6), bias)]),
    )
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
    )
    return g.simulate(
        satellite,
        g.Environment(),
        g.DynamicsConfig(),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=2.0, progress=False),
        resultsformat=g.ResultsFormat(gnss_reading=True),
        backend=backend,
        seed=44,
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("bias", [np.zeros(6), np.array([1.0, -2.0, 3.0, 0.01, -0.02, 0.03])])
def test_gnss_cpp_replay(backend: str, bias: np.ndarray, tmp_path: Path) -> None:
    original = _run(backend, bias)
    loaded = g.SimulationResult.load(original.save(tmp_path / "gnss.h5"))
    readings = original.satellites["sat_000"].fields["gnss_reading"]
    assert readings.shape == (3, 6) and np.isfinite(readings).all()
    np.testing.assert_array_equal(
        loaded.rerun().satellites["sat_000"].fields["gnss_reading"], readings
    )
    receiver = loaded.to_inputs(backend="C")["satellite"].adcs.sensors[0]
    np.testing.assert_array_equal(receiver.bias, bias)
    replay = loaded.rerun(backend="C")
    np.testing.assert_allclose(
        replay.satellites["sat_000"].fields["gnss_reading"], readings, rtol=0, atol=1e-8
    )


def test_cpp_replay_still_rejects_different_gnss_bias() -> None:
    run = _run("Python", np.ones(6))
    satellite = cast(dict[str, Any], run.satellites["sat_000"].satellite_config)  # pyright: ignore[reportUnknownMemberType]
    config = satellite["sensors"][0]["config"]
    different = np.ones(6)
    different[-1] = np.nextafter(1.0, 2.0)
    for bad in (different, np.ones((2, 3)), np.ones(6, dtype=np.float32)):
        config["current_bias"] = bad
        with pytest.raises(codecs.CodecError, match=r"cannot restore GNSS\.bias"):
            run.to_inputs(backend="C")


@pytest.mark.parametrize("as_tuple", [False, True])
def test_read_only_vector_keeps_exact_array_checks(as_tuple: bool) -> None:
    class Mount:
        @property
        def axis(self) -> list[float] | tuple[float, ...]:
            return (1.0, -0.0, 0.0) if as_tuple else [1.0, -0.0, 0.0]

    mount = Mount()
    expected = np.array([1.0, -0.0, 0.0])
    satellite_codec._set(mount, "axis", expected)  # pyright: ignore[reportPrivateUsage]
    for different in (np.abs(expected), expected.reshape(1, 3), expected.astype(np.float32)):
        with pytest.raises(codecs.CodecError, match=r"cannot restore Mount\.axis"):
            satellite_codec._set(mount, "axis", different)  # pyright: ignore[reportPrivateUsage]
