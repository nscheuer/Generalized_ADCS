"""Rust coupled simulation orchestration exposed through PyO3."""
from ._simulate import simulate as _rust_simulate
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.validation import validate_simulation_config

__all__ = ["MonteCarloResult", "ResultsFormat", "SatelliteResult", "SimulationResult", "simulate"]


def simulate(satellite, environment, dynamics, state, solver, backend="Rust", resultsformat=None, seed=0):
    """Validate configuration and run the Rust simulation entrypoint."""
    backend = normalize_backend(backend)
    validate_simulation_config(satellite, backend)
    return _rust_simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=backend,
        resultsformat=resultsformat,
        seed=seed,
    )
