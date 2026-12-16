"""C++ implementations of ADCS Omni components."""
from functools import partial

from GenADCS.backends.shared.montecarlo import MCConfig, MonteCarloConfig, simulate_mc as _simulate_mc
from .simulate import MonteCarloResult, ResultsFormat, SimulationResult, simulate
from .simulate_constellation import simulate_constellation

simulate_mc = partial(_simulate_mc, backend="C")

__all__ = [
    "MCConfig",
    "MonteCarloConfig",
    "MonteCarloResult",
    "ResultsFormat",
    "SimulationResult",
    "simulate",
    "simulate_constellation",
    "simulate_mc",
]
