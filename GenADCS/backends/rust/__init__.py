"""Rust-backed ADCS Omni components."""

from functools import partial

from GenADCS.backends.shared.montecarlo import MCConfig, MonteCarloConfig
from GenADCS.backends.shared.montecarlo import simulate_mc as _simulate_mc

# Bind functions after Python attaches the same-named submodules to this package.
from .simulate import MonteCarloResult, ResultsFormat, SimulationResult, simulate
from .simulate_constellation import simulate_constellation

simulate_mc = partial(_simulate_mc, backend="Rust")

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
