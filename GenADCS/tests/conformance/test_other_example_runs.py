"""Short runs of the constellation, Monte Carlo, input/output and benchmark examples.

Each example runs its real setup for a few steps. This checks that it still
starts, solves and reports; it does not check accuracy or timing.
"""

import sys
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_BACKENDS = {"Python": "python", "C": "cpp", "Rust": "rust"}


@pytest.fixture(autouse=True)
def _keep_import_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # The examples put the repository root on the path.
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Import an example and limit each of its simulations to ``steps`` steps."""

    def _load(name: str, steps: int, entry: str = "simulate") -> Any:
        example = import_module(f"GenADCS.examples.other.{name}")
        run = getattr(example, entry)

        def short_run(
            satellite: Any,
            environment: Any,
            dynamics: Any,
            state: Any,
            solver: Any,
            *args: Any,
            **kw: Any,
        ) -> Any:
            dt = solver.dt if hasattr(solver, "propagator") else solver.attitude.dt
            solver = replace(solver, tf=steps * dt, progress=False)
            if "resultsformat" in kw:
                fmt = kw["resultsformat"]
                kw["resultsformat"] = replace(fmt, N=min(fmt.N, steps))
            return run(satellite, environment, dynamics, state, solver, *args, **kw)

        monkeypatch.setattr(example, entry, short_run)
        return example

    return _load


def _omm(name: str, number: int, anomaly_deg: float) -> dict[str, Any]:
    # Made-up elements of a 560 km Sun-synchronous orbit, in the CelesTrak format.
    return {
        "OBJECT_NAME": name,
        "OBJECT_ID": "2020-001A",
        "EPOCH": "2025-11-21T12:00:00.000000",
        "MEAN_MOTION": 15.0,
        "ECCENTRICITY": 0.001,
        "INCLINATION": 97.6,
        "RA_OF_ASC_NODE": 30.0,
        "ARG_OF_PERICENTER": 90.0,
        "MEAN_ANOMALY": anomaly_deg,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": number,
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 1,
        "BSTAR": 1e-4,
        "MEAN_MOTION_DOT": 0.0,
        "MEAN_MOTION_DDOT": 0.0,
    }


@pytest.mark.parametrize("backend", _BACKENDS)
def test_iceye_example(backend: str) -> None:
    # Fixed records replace the download.
    example = import_module("GenADCS.examples.other.constellation.iceye")
    records = [_omm("ICEYE-A", 90001, 0.0), _omm("ICEYE-B", 90002, 180.0)]
    names, result = example.simulate_iceye(records, backend=backend, tf_s=20.0, show=False)
    assert names == ["ICEYE-A", "ICEYE-B"]
    first: Any
    second: Any
    first, second = (sat.fields["satellite_position"] for sat in result.satellites.values())
    radii_km = np.sqrt(np.sum(np.concatenate((first, second)) ** 2, axis=1)) / 1e3
    assert np.all(np.abs(radii_km - 6378.137 - 550.0) < 50.0)
    # Half an orbit apart, so on opposite sides of the Earth.
    assert np.dot(first[0], second[0]) < -0.99 * np.linalg.norm(first[0]) ** 2


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name, members", [("leader_follower", 2), ("large_constellation", 12)])
def test_constellation_example(name: str, members: int, backend: str, load: Any) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    example = load(f"constellation.{name}", 20, "simulate_constellation")
    try:
        result = example.main(backend=backend, show=False)
    finally:
        plt.close("all")
    assert result.backend == backend
    assert len(result.satellites) == members
    for satellite in result.satellites.values():
        np.testing.assert_array_equal(satellite.times_s, [0.0, 10.0, 20.0])
        assert np.isfinite(satellite.satellite_position).all()
        assert np.isfinite(satellite.satellite_rate).all()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_monte_carlo_example(
    backend: str, load: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import GenADCS

    example = load("monte_carlo.reaction_wheel_slew_mc", 8, "simulate_mc")
    output = tmp_path / "runs.h5"
    argv = ["example", "--runs", "2", "--backend", backend, "--save", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    example.main()
    runs = GenADCS.MonteCarloResult.load(output)
    assert len(runs) == 2 and not runs.failures
    starts: list[Any] = [sat.fields["satellite_attitude"][0] for sat in runs.satellite("sat_000")]
    assert np.abs(starts[0] - starts[1]).max() > 1e-3


@pytest.mark.parametrize("backend", _BACKENDS)
def test_model_satellite_example(backend: str, load: Any) -> None:
    example = load("hardware.example_model_satellite", 100)
    results = example.main(show=False, backend=backend)
    final = {
        error: result.satellites["sat_000"].satellite_attitude[-1]
        for error, result in results.items()
    }
    assert list(final) == [-0.3, 0.0, 0.3]
    # The assumed inertia changes the commands, so the three motions differ.
    assert np.abs(final[-0.3] - final[0.0]).max() > 1e-5
    assert np.abs(final[0.3] - final[0.0]).max() > 1e-5


def test_custom_estimator_example(capsys: pytest.CaptureFixture[str]) -> None:
    example = import_module(
        "GenADCS.examples.other.hardware.ADCS_subsystem.estimator.example_custom_estimator"
    )
    example.main()
    text = capsys.readouterr().out
    rates = [float(line.split("=")[1].split()[0]) for line in text.splitlines() if "z rate" in line]
    assert abs(rates[0] - rates[1]) < 0.01


@pytest.mark.parametrize("name", ["python", "cpp", "rust"])
def test_input_output_example(
    name: str, load: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = load(f"input_output.{name}_simulationresult", 8)
    # The example saves next to its own file.
    monkeypatch.setattr(example, "__file__", str(tmp_path / "example.py"))
    loaded = example.main()
    assert (tmp_path / "example.h5").is_file()
    satellite = loaded.satellites["sat_000"]
    np.testing.assert_array_equal(satellite.times_s, [0.0, 1.0, 2.0])
    assert satellite.satellite_rate is None


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "name",
    [
        "coupled_solver_rk4",
        "coupled_solver_dop853",
        "keplerian_solver_rk4",
        "keplerian_solver_reference",
    ],
)
def test_single_run_benchmark(
    name: str, backend: str, load: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = load(f"benchmarks.{name}", 8)
    monkeypatch.setattr(example, "backend", _BACKENDS[backend])
    result = example.main()
    assert result.backend == backend
    assert result.satellites["sat_000"].times_s[-1] == 2.0


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("benchmarks.compare_native_backends", "--steps 8 --repeats 1"),
        ("benchmarks.monte_carlo_scaling", "--steps 10 --runs 2 --workers 2"),
        ("benchmarks.single_import_backend_switch", "--steps 8 --repeats 1"),
        ("benchmarks.single_import_backend_switch", "--steps 8 --repeats 1 --adaptive"),
        (
            "hardware.ADCS_subsystem.controllers.benchmark_custom_controller",
            "--seconds 1 --pairs 1 --n 2 --estimate",
        ),
        (
            "hardware.ADCS_subsystem.estimator.benchmark_custom_estimator",
            "--seconds 1 --pairs 1 --n 2",
        ),
    ],
)
def test_comparison_benchmark(
    name: str,
    arguments: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # These compare the results of their runs themselves and raise if they differ.
    example = import_module(f"GenADCS.examples.other.{name}")
    monkeypatch.setattr(sys, "argv", ["benchmark", *arguments.split()])
    example.main()
    assert capsys.readouterr().out
