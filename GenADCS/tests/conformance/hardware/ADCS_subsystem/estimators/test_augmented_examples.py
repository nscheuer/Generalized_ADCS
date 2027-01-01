"""Smoke-run the augmented-estimator examples on the Python, C++, and Rust backends."""

from importlib import import_module
import sys
from typing import Any

import numpy as np
import pytest

import GenADCS

EXAMPLES = "GenADCS.examples.other.hardware.ADCS_subsystem.estimator"

# Each example's result field and final time, as written in the example.
CASES = {
    "sensor_bias": ("estimated_sensor_biases", 120.0),
    "inertia": ("estimated_inertia", 180.0),
    "external_torque": ("estimated_external_torque", 240.0),
    "residual_dipole": ("estimated_residual_dipole", 300.0),
}
# Truth the examples configure. The gyroscope noise is 1e-4 rad/s per sample and
# 120 s at 0.5 s gives 240 samples, so its bias is known to about 6.5e-6 rad/s.
TRUE_GYRO_BIAS = np.array([4.0e-3, -3.0e-3, 2.5e-3])
TRUE_RESIDUAL_DIPOLE = np.array([0.4, -0.3, 0.2])
# The gravity gradient adds less than 1e-7 N m to this.
TRUE_EXTERNAL_TORQUE = np.array([4.0e-6, -3.0e-6, 2.0e-6])
# The inertia examples command rate steps about every axis (persistent
# excitation) and start 16-35 % off in each principal moment.
TRUE_INERTIA = np.array([[0.14, 0.01, -0.005], [0.01, 0.11, 0.004], [-0.005, 0.004, 0.06]])
INERTIA_PRINCIPAL_RTOL = 1e-2
# Names simulate() accepts for the backend each example is asked to run on.
BACKEND_NAMES = {"python": ("python",), "cpp": ("c", "cpp", "c++"), "rust": ("rust",)}


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("quantity", tuple(CASES))
@pytest.mark.parametrize("estimator", ("mekf", "ukf", "srukf"))
def test_augmented_example_runs_on_requested_backend(
    estimator: str, quantity: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seen: list[Any] = []
    simulate = GenADCS.simulate

    def recording_simulate(*args: Any, **kwargs: Any) -> Any:
        default = args[5] if len(args) > 5 else "Python"
        seen.append(kwargs.get("backend", default))
        return simulate(*args, **kwargs)

    monkeypatch.setattr(GenADCS, "simulate", recording_simulate)
    monkeypatch.setattr(sys, "path", list(sys.path))
    example = import_module(f"{EXAMPLES}.example_augmented_{estimator}_{quantity}")
    try:
        result = example.run_example(show=False, backend=backend)
    finally:
        plt.close("all")

    assert [str(name).lower() for name in seen] in [[name] for name in BACKEND_NAMES[backend]]
    field, final_time = CASES[quantity]
    rows = result.satellites["sat_000"]
    assert rows.times_s[-1] == pytest.approx(final_time)
    estimate = np.asarray(getattr(rows, field))[-1]
    assert np.all(np.isfinite(estimate))
    if quantity == "sensor_bias":
        np.testing.assert_allclose(estimate[:3], TRUE_GYRO_BIAS, atol=5e-5)
    if quantity == "residual_dipole":
        np.testing.assert_allclose(estimate, TRUE_RESIDUAL_DIPOLE, atol=1e-2)
    if quantity == "external_torque":
        np.testing.assert_allclose(estimate, TRUE_EXTERNAL_TORQUE, atol=5e-7)
    if quantity == "inertia":
        error = example.principal_inertia_error(getattr(rows, field), TRUE_INERTIA)
        assert np.all(np.abs(error[0]) > 0.15)
        assert np.all(np.abs(error[-1]) < INERTIA_PRINCIPAL_RTOL)
