"""Settings that ``Solver(coupled=...)`` takes from the ``CoupledSolver`` instead."""

import warnings
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(params=["python", "cpp", "rust"])
def backend(request: pytest.FixtureRequest) -> Any:
    package = f"GenADCS.backends.{request.param}"
    solver = import_module(f"{package}.solver")
    propagation = import_module(f"{package}.propagation")
    return SimpleNamespace(
        Solver=solver.Solver,
        CoupledSolver=solver.CoupledSolver,
        CoupledRK4Propagator=propagation.CoupledRK4Propagator,
    )


def _coupled(backend: Any, **settings: Any) -> Any:
    return backend.CoupledSolver(backend.CoupledRK4Propagator(0.5), tf=10.0, **settings)


def test_a_different_tf_is_rejected(backend: Any) -> None:
    with pytest.raises(ValueError, match="^tf=5.0 differs .*set it on the CoupledSolver"):
        backend.Solver(coupled=_coupled(backend), tf=5.0)


@pytest.mark.parametrize("setting", [{"progress": False}, {"progress_chunk_steps": 7}])
def test_different_progress_settings_warn(backend: Any, setting: dict[str, Any]) -> None:
    message = f"^{next(iter(setting))}=.*set it on the CoupledSolver"
    with pytest.warns(UserWarning, match=message) as caught:
        backend.Solver(coupled=_coupled(backend), **setting)
    assert [warning.filename for warning in caught] == [__file__]


def test_equal_and_default_settings_are_accepted(backend: Any) -> None:
    inner = _coupled(backend, progress=False, progress_chunk_steps=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backend.Solver(coupled=inner, tf=10.0, progress=False, progress_chunk_steps=7)
        backend.Solver(coupled=inner)
