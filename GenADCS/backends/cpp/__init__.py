"""C++ implementations of GenADCS components."""
from functools import partial

from GenADCS.backends.shared.onboard_inputs import OnboardInputs
from GenADCS.backends.shared.montecarlo import MCConfig, MonteCarloConfig, simulate_mc as _simulate_mc
from GenADCS.backends.shared.montecarlo_model import with_model_dipole
from .simulate import MonteCarloResult, ResultsFormat, SimulationResult, simulate
from .simulate_constellation import simulate_constellation

simulate_mc = partial(_simulate_mc, backend="C")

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
