"""Coverage gaps are invalid model inputs, independent of the backend."""

from importlib import import_module

import numpy as np
import pytest


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
@pytest.mark.parametrize("name", ["IGRF14", "CHAOS8", "DE421"])
@pytest.mark.parametrize("epoch", [2381545.0, 2521545.0])
def test_epochs_outside_model_coverage(backend: str, name: str, epoch: float) -> None:
    env = import_module(f"GenADCS.backends.{backend}.environment")
    model = getattr(env, name)()
    if name == "DE421":
        target = 0
        methods = ("position", "velocity", "position_eci", "velocity_eci", "state_eci")
    else:
        target = np.array([7e6, 0.0, 0.0])
        methods = ("field", "field_inertial_tesla")
    for method in methods:
        evaluate = getattr(model, method)
        assert np.all(np.isfinite(evaluate(target, 2459000.5)))
        with pytest.raises(ValueError):
            evaluate(target, epoch)
