Monte Carlo
===========

``GenADCS.backends.shared.montecarlo`` runs ensembles of randomized
simulations across every backend. :func:`simulate_mc` draws per-run inputs from
an :class:`MonteCarloConfig`, executes the runs in parallel, and collects the
outcome in a :class:`~GenADCS.backends.shared.simulationresult.MonteCarloResult`
that keeps the successful runs, their seeds, their randomized parameters, and
any failures.

Overview
--------

Each Monte Carlo run materializes its own ``(satellite, dynamics, state,
solver)`` tuple from the configuration before the native integrator is invoked,
so every backend sees identical inputs and the ensemble stays reproducible for
a given ``seed``. Runs that raise are collected in ``failures`` instead of
aborting the ensemble; each entry records the run key, seed, error type,
message, traceback, and the parameter draws made so far.

The Python backend runs in a process pool (the GIL otherwise caps Numba
scaling); the C++ and Rust backends release the GIL, so they use worker threads
to avoid per-task pickling.

Fields accept either a sampler callable ``fn(rng) -> value`` (drawn once per
run) or a fixed value reused for every run. Short aliases ``q`` (``attitude``),
``w`` (``rate``), and ``h`` (``wheel_momentum``) are supported.

Example
-------

.. code-block:: python

    import numpy as np
    from GenADCS import MCConfig, simulate_mc

    def random_attitude(rng: np.random.Generator) -> np.ndarray:
        q = rng.standard_normal(4)
        return q / np.linalg.norm(q)

    mc_config = MCConfig(
        q=random_attitude,
        w=lambda rng: rng.uniform(-0.01, 0.01, size=3),
        mass=lambda rng: rng.uniform(10.0, 14.0),
        dt=0.25,
        tf=10.0,
    )

    result = simulate_mc(
        satellite, environment, dynamics, state, solver,
        mc_config, n_runs=100, backend="Python", seed=0, max_workers=4,
    )

    for run_key, run in result.runs.items():
        attitude = run.satellites["sat_000"].satellite_attitude
    print(result.failures)  # None when every run succeeded

API
---

.. autoclass:: GenADCS.backends.shared.montecarlo.MonteCarloConfig
   :members:
   :undoc-members: false
   :show-inheritance:

.. autofunction:: GenADCS.backends.shared.montecarlo.simulate_mc

.. autoclass:: GenADCS.backends.shared.simulationresult.MonteCarloResult
   :members:
   :undoc-members: false
   :show-inheritance:
