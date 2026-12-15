"""Exercise the regular Python estimator example and its published output."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_custom_estimator_example(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    example = import_module(
        "GenADCS.examples.hardware.ADCS_subsystem.estimator.example_custom_estimator"
    )
    simulate = example.simulate
    runs: list[Any] = []

    def record(**kwargs: Any) -> Any:
        result = simulate(**kwargs)
        runs.append(result.satellites["sat_000"])
        return result

    monkeypatch.setattr(example, "simulate", record)
    example.main()
    (run,) = runs

    # One sample every 0.1 s including the initial gyro reading. Compare the
    # recursive estimate to a batch mean of the actual noisy measurements.
    t = np.arange(81) * 0.1
    n = np.arange(1, 82)
    np.testing.assert_allclose(run.times_s[::2], t)
    gyro = run.gyroscope_reading[::2, 2]
    assert np.isfinite(gyro).all()
    assert np.isnan(run.gyroscope_reading[1::2]).all()
    rate = np.zeros((len(t), 3))
    rate[:, 2] = np.cumsum(gyro) / n
    np.testing.assert_allclose(run.estimated_rate[::2], rate, rtol=0, atol=1e-12)

    # The inertial-to-body rotation is the inverse of the estimated spin.
    angle = -t * rate[:, 2]
    q = np.asarray(run.estimated_attitude[::2], dtype=float)
    np.testing.assert_allclose(np.sum(q**2, axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(q[:, 1:3], 0.0, atol=1e-12)
    np.testing.assert_allclose(2 * q[:, 0] * q[:, 3], np.sin(angle), rtol=0, atol=1e-12)
    np.testing.assert_allclose(1 - 2 * q[:, 3] ** 2, np.cos(angle), rtol=0, atol=1e-12)

    # Only one random variable drives both errors. Its variance is the
    # per-sample gyro variance divided by the number of independent readings.
    jacobian = np.zeros((len(t), 6, 1))
    jacobian[:, 2, 0] = -t
    jacobian[:, 5, 0] = 1.0
    covariance = (jacobian @ jacobian.transpose(0, 2, 1)) * (0.01**2 / n)[:, None, None]
    np.testing.assert_allclose(
        run.estimated_covariance[::2].reshape(-1, 6, 6), covariance, rtol=0, atol=1e-15
    )

    assert example.__file__ is not None
    script = Path(example.__file__).resolve()
    root = script.parents[5]
    guide = root / "docs/source/backends/hardware/custom_estimator.md"
    command = f"$ python {script.relative_to(root).as_posix()}"
    output = capsys.readouterr().out
    assert output.startswith("Python updates = 81 from 0.0 to 8.0 s\n")
    assert f"{command}\n{output}```" in guide.read_text(encoding="utf-8")
