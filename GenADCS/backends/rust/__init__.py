"""Rust-backed ADCS Omni components."""

__all__ = ["ResultsFormat", "RunConfig", "SimulationResult", "SimulationResults", "load_run", "save_run",
           "simulate", "simulate_constellation"]


def __getattr__(name):
    if name == "simulate_constellation":
        from importlib import import_module
        mod = import_module(".simulate_constellation", __name__)
        return getattr(mod, name)
    if name in ("RunConfig", "load_run", "save_run"):
        from GenADCS.backends.shared import runconfig
        return getattr(runconfig, name)
    if name == "SimulationResults":
        from GenADCS.backends.shared.simulationresult import SimulationResults
        return SimulationResults
    if name in __all__:
        from importlib import import_module
        simulation = import_module(".simulate", __name__)
        return getattr(simulation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

