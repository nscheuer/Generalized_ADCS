"""Smoke tests for the public examples on the regular integration job."""

import sys
from importlib import import_module

import numpy as np
import pytest


def test_quest_example_keeps_the_estimate_at_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    example = import_module(
        "GenADCS.examples.other.hardware.ADCS_subsystem.estimator.example_quest_warm_start"
    )
    runs = example.run_example()
    # At 10 s the example switches from QUEST to a tight-prior MEKF.
    # Compare each estimate to truth through the absolute quaternion dot.
    for name in ("quest_warm_start", "quest_cold_reset"):
        rows = runs[name].satellites["sat_000"]
        assert rows.times_s[10] == 10.0
        dot = abs(rows.estimated_attitude[10] @ rows.satellite_attitude[10])
        error_deg = 2 * np.degrees(np.arccos(np.clip(dot, 0.0, 1.0)))
        if name == "quest_warm_start":
            assert error_deg < 5
        else:
            assert error_deg > 20


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_hohmann_plot_example(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sys, "path", list(sys.path))
    example = import_module("GenADCS.examples.other.plotting.position.hohmann_transfer")
    try:
        result = example.main(backend=backend, show=False)
        rows = result.satellites["sat_000"]
        assert result.backend == backend
        # The two finite burns target a 1000 km circular orbit. Allow 10 km
        # for the finite burn duration and one-second switching cadence.
        radius = np.linalg.norm(rows.satellite_position[-1])
        assert radius == pytest.approx(7_378_137.0, abs=10_000)
        assert len(plt.gcf().axes) >= 4
    finally:
        plt.close("all")
