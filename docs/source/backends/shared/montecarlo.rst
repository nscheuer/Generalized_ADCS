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

The import determines the default backend. Importing ``simulate_mc`` from
``GenADCS``, ``GenADCS.backends.python`` or ``GenADCS.backends.shared.montecarlo``
selects ``"Python"``. Importing it from ``GenADCS.backends.cpp`` selects ``"C"``
and from ``GenADCS.backends.rust`` selects ``"Rust"``. Pass ``backend=`` to
override any of these defaults for a single call.

Each Monte Carlo run materializes its own ``(satellite, dynamics, state,
solver)`` tuple from the configuration before the native integrator is invoked,
so every backend sees identical inputs and the ensemble stays reproducible for
a given ``seed``. Runs that raise are collected in ``failures`` instead of
aborting the ensemble; each entry records the run key, seed, error type,
message, traceback, and the parameter draws made so far.

The Python backend runs in a process pool (the GIL otherwise caps Numba
scaling); the C++ and Rust backends release the GIL, so they use worker threads
to avoid per-task pickling.

Each call keeps its own backend, environment, solver and output settings, even
when calls overlap in different threads. Keep the supplied objects unchanged
until the call returns. Native cancellation still uses a process-wide flag.
If you need to interrupt one native ensemble independently, run it in a
separate process.

What does flight software know?
--------------------------------

Use the spacecraft passed to ``simulate_mc`` as the design. For example,
suppose a CAD model predicts a principal inertia of 0.040 kg m² and a
particular build has 0.050 kg m². The controller and estimator still use
0.040 kg m². The plant responds to torque with the actual 0.050 kg m².

.. code-block:: python

   from GenADCS import OnboardInputs

   # Same inertia draw in each comparison. Start both with the same seed.
   config = MCConfig(inertia=lambda rng: design.geometry.inertia * rng.uniform(0.95, 1.05))
   args = (design, environment, dynamics, state, solver, config)
   # Both studies use their estimator for attitude and angular rate.
   inputs = OnboardInputs(orbit="ideal", wheel_momentum="ideal")
   uncertain = simulate_mc(*args, seed=42, onboard_inputs=inputs)
   calibrated = simulate_mc(
       *args, seed=42, model_satellite="as_built", onboard_inputs=inputs
   )

The hardware model changes what the flight computer knows about each
draw. Even an as-built model does not provide an attitude, angular rate,
orbit or wheel reading. Choose these independently with ``onboard_inputs``.
For multiple spacecraft, the argument also accepts one selection per member.

Choose the model to match the question.

- Omit ``model_satellite`` to study manufacturing uncertainty. The model
  keeps the original geometry, wheel axes, rotor inertias, torque limits
  and sensor orientations. It assumes zero sensor and thruster bias and
  misalignment. An explicit inertia on a filter still takes precedence.
- Pass ``model_satellite=calibration`` to supply the particular hardware
  values known to flight software. The model and the plant must describe
  the same devices in the same order.
- Pass ``model_satellite="as_built"`` to give flight software the sampled
  hardware and calibration for each trial. This reproduces the earlier
  Monte Carlo assumption for hardware draws.

For fleets, ``model_satellites`` takes one choice to broadcast or one
per member. For instance, ``model_satellites=[None, "as_built"]`` leaves
the first member on its own design and calibrates the second to its draw.
Each run keeps its sampled initial state, estimator prior, goals and timing.

For individual attitude filters, ``estimator_models`` accepts the same
mapping or pairs as ``simulate``. For a fleet, supply one mapping or iterable
of pairs per spacecraft in state order, with ``None`` for any member that
keeps its default. Name each filter by the estimator on the original design.

.. code-block:: python

   pairs = [(design.adcs.estimator, calibrated_hardware)]
   study = simulate_mc(*args, estimator_models=pairs, seed=42)

The fixed hardware follows the filter through copies and estimator prior
draws. A missing filter or a different estimator class in a custom draw
fails that trial. A pair ``(filter, None)`` gives that filter the drawn
hardware. Its assumed fixed magnetic moment still comes from the design.
The controller and orbit filter keep their own model.

For a replayable study, ``study.rerun()`` repeats the saved trials with
their sampled hardware and individual filter calibrations. It does not
draw new spacecraft or call the original sampling functions. To inspect
the assignments for the first trial, use
``study[0].to_inputs()["estimator_models"]`` if you supplied overrides.
Check ``study.rerunnable`` before replaying the whole study. If a trial
failed, you can still replay a successful, fully recorded trial on its own.

The physical GNSS receiver generates the observations. With a prior variance
of 100 m² and a design measurement variance of 1 m², the first direct
position update in ``OrbitEKF`` gives about 0.99 m². A draw with 25 m²
measurement variance gives 20 m² only if the filter also assumes 25 m²,
for instance with ``model_satellite="as_built"``.

The allocator plans with the expected motor limit. The plant clips to its
physical limit and applies torque about the actual wheel axes. A wheel
model can therefore request 0.02 N m while a weaker motor delivers 0.015 N m.
Set a tilted wheel's actual ``orientation`` in a custom draw. The existing
unsupported wheel and magnetorquer bias and misalignment fields still raise.

When a filter predicts disturbance torques, it uses the model's panels and
thruster geometry, along with the commanded thruster schedule. A sampled
static residual magnetic dipole changes the plant. Its prediction uses
the original dynamics setting by default. To override that assumption
for every trial, pass ``model_satellite=with_model_dipole(design, vector)``
with a body-frame moment in A m². The ``"as_built"`` option instead
supplies each draw's realized moment.
The environment and the filter's choice of prediction terms stay shared.

An ``MCConfig.custom`` sampler receives an independent copy of each trial's
hardware, dynamics and initial state. A Python controller or estimator
keeps its callable, including any captured objects. Use the callback's
state vector for memory that should reset between runs. For Python callbacks
that cannot be sent to a worker process, use ``max_workers=1``.
A callback that changes
the device layout must supply compatible hardware or use the as-built
choice. Saved results retain separate hardware models for replay when
their components can be stored. Check ``rerunnable`` before replaying a
result with custom components.

Sampling inputs
---------------


Fields accept either a sampler callable ``fn(rng) -> value`` (drawn once per
run) or a fixed value reused for every run. Short aliases ``q`` (``attitude``),
``w`` (``rate``), and ``h`` (``wheel_momentum``) are supported.

A sampler may have default arguments, for example
``MCConfig(mass=lambda rng, nominal=12.0: rng.normal(nominal, 0.1))``.
The runner passes just the random generator.

For ``sensor_biases``, a numeric draw sets the initial offset while keeping
the sensor's drift, random walk, bounds and scale-factor error. Return a
complete ``Bias`` model to replace those settings too. For example,
``FixedBias(0.0)`` removes the drift and scale-factor error as well as the
initial offset. A draw replaces only the selected device. ADCS mode masks,
OBC bindings and telecommands that refer to the device itself follow its
replacement in that trial, including when running a fleet.

In ``parameters[run_key]["sensor_biases"]``, a numeric draw retains its
scalar or vector form. A full model records ``bias``, ``std_bias``,
``bounds``, ``drift_rate`` and ``scale_factor_error`` as lists. Each
unbounded component of a lower or upper limit is stored as ``None``.

For a constellation, pass a single satellite, dynamics configuration or
Monte Carlo configuration to share it across the states. A sequence must
have one entry per state. The entire run shares one time grid. For each of
``dt`` and ``tf``, the first configuration to supply that field sets it for
all satellites. For example, ``[MCConfig(dt=0.25), MCConfig(tf=1.0)]``
runs both satellites for one second at quarter-second intervals.

For ``S`` satellites, run ``r`` now reserves ``S`` noise seeds starting at slot
``r * S`` (counting from zero). This prevents reuse of sensor noise across
runs and changes the noise after the first run for multi-satellite ensembles.
This noise allocation leaves single-satellite runs and standalone
constellations unchanged. To replay a constellation run, pass
``result.seeds[run_key]`` as the ``seed`` to ``simulate_constellation`` with that
run's sampled inputs.

Parameter draws use a separate stream for each combination of study seed
and zero-based trial index. Earlier versions could give seed 0, trial 1
and seed 4294967296, trial 0 identical parameter draws. Both inputs now
have fixed positions in the stream initializer. Existing draws are unchanged
when both numbers fit in 32 bits. For larger values, regenerating a study
can change the draws. Replaying stored trial inputs bypasses the sampler.

A complete ``orbit`` supplies its own epoch. To draw ``julian_date`` separately,
use Cartesian or Keplerian inputs or retain the initial orbit's coordinates.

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

Replay saved trials
-------------------

Saving an ensemble records the inputs that each successful trial actually
used. Replay uses those inputs and seeds directly. It never executes the
original sampling functions. For bitwise comparison, use the same backend,
GenADCS version and machine.

.. code-block:: python

    result.save("trials.h5")
    saved = g.MonteCarloResult.load("trials.h5")
    trial = saved.runs["run_000"]
    if trial.rerunnable:
        repeated_trial = trial.rerun()
    if saved.rerunnable:
        repeated_ensemble = saved.rerun()

A complete replay runs members in order. Each trial must have a complete
version 4 run configuration. If a trial failed or has an unsupported
configuration, replay other available members individually. Earlier
ensembles with the same file schema still load for analysis.

The two file layouts have independent versions. Single runs use schema 5
with satellites at the root. Ensembles use schema 6 with
``kind="monte_carlo"`` and one group per trial. Within a trial, the optional
``configuration`` group sits alongside the satellites. Identical input
blocks can share storage through HDF5 hard links. Editing a linked block
in place changes every link to it.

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
