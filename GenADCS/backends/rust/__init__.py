"""Rust-backed GenADCS components."""

from functools import partial

from GenADCS.backends.shared.onboard_inputs import OnboardInputs
from GenADCS.backends.shared.montecarlo import MCConfig, MonteCarloConfig
from GenADCS.backends.shared.montecarlo import simulate_mc as _simulate_mc
from GenADCS.backends.shared.montecarlo_model import with_model_dipole

# Bind functions after Python attaches the same-named submodules to this package.
from .simulate import MonteCarloResult, ResultsFormat, SimulationResult, simulate
from .simulate_constellation import simulate_constellation

simulate_mc = partial(_simulate_mc, backend="Rust")

__all__ = [
    "MCConfig",
    "OnboardInputs",
    "MonteCarloConfig",
    "MonteCarloResult",
    "ResultsFormat",
    "SimulationResult",
    "simulate",
    "simulate_constellation",
    "simulate_mc",
    "with_model_dipole",
]
