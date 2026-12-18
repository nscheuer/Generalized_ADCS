"""C++ solver wrappers and native solver configuration."""  # noqa: N999 (GenADCS)

try:
    from ._solver import CoupledSolver, Solver
except ModuleNotFoundError as exc:
    if exc.name != "GenADCS.backends.cpp.solver._solver":
        raise
    hint = "From the GenADCS source root, run 'just -f build.cpp.just build' in this environment."
    raise ModuleNotFoundError(f"{exc}. {hint}", name=exc.name, path=exc.path) from exc

from .attitude_solver import AttitudeSolver
from .orbital_solver import OrbitalSolver

__all__ = ["CoupledSolver", "Solver", "AttitudeSolver", "OrbitalSolver"]
