"""Rust-backed ADCS Omni components."""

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


def __getattr__(name):
    if name in ("MCConfig", "MonteCarloConfig", "simulate_mc"):
        from importlib import import_module
        mod = import_module("GenADCS.backends.shared.montecarlo")
        if name == "simulate_mc":
            from functools import partial

            globals()[name] = partial(mod.simulate_mc, backend="Rust")
            return globals()[name]
        return getattr(mod, name)
    if name == "simulate_constellation":
        from importlib import import_module
        mod = import_module(".simulate_constellation", __name__)
        return getattr(mod, name)
    if name in __all__:
        from importlib import import_module
        simulation = import_module(".simulate", __name__)
        return getattr(simulation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

