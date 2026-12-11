"""The OBC state machine ticks every ``obc.N`` steps on every backend and solver.

Expected values are counted here by integer arithmetic on the step index, not
taken from another backend or solver:

- The OBC ticks at steps ``0, obc.N, 2 obc.N, ...``, whatever the ADCS and
  output cadences are.
- ``After(d)`` leaves a mode at the first OBC tick at least ``d`` seconds after
  the mode was entered.
- In a chain of modes joined by ``After(d)`` with ``d`` shorter than one OBC
  period, every tick after the first moves one mode on. The mode index at step
  ``s`` is then the number of OBC ticks so far, ``s // obc.N``.
- With one transition ``After(d)``, the switch is at step
  ``obc.N * ceil(d / (obc.N * dt))``.

All times are exact in binary (``dt = 0.25 s``), so no tick sits on a rounding
edge.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
    Mode,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal

BACKENDS = ("Python", "C", "Rust")
PROPAGATORS = ("coupled_rk4", "coupled_dop853")
DT = 0.25
STEPS = 60
RADIUS = 7_000_000.0

# (adcs.N, obc.N, ResultsFormat.N, ADCS state machine present). In each case
# obc.N is not a multiple of the other cadences' common divisor.
CADENCES = pytest.mark.parametrize(
    ("adcs_every", "obc_every", "record_every", "adcs_modes"),
    [(2, 3, 2, True), (2, 3, 4, True), (2, 5, 4, True), (1, 3, 4, False)],
    ids=("adcs2-obc3-rows2", "adcs2-obc3-rows4", "adcs2-obc5-rows4", "obc3-rows4"),
)


def _obc_mode(
    backend: str,
    propagator: str,
    adcs_every: int,
    obc_every: int,
    record_every: int,
    adcs_modes: bool,
    mode_count: int,
    after_s: float,
    progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Recorded step index and OBC mode index of a chain of ``After`` modes."""
    names = [f"mode_{index}" for index in range(mode_count)]
    obc = OBCSubsystem(
        N=obc_every,
        state_machine=OBCStateMachine(
            initial=names[0],
            modes=[
                Mode(name, bindings={"adcs": "idle"} if adcs_modes else {})
                for name in names
            ],
            transitions=[
                Transition(source, target, After(after_s))
                for source, target in zip(names[:-1], names[1:])
            ],
        ),
    )
    adcs = ADCSSubsystem(
        N=adcs_every,
        state_machine=(
            ADCSStateMachine(
                initial="idle",
                modes=[ADCSMode("idle", goal=NoGoal(), controller=NoController())],
            )
            if adcs_modes
            else None
        ),
    )
    environment = Environment(planetary_body=Earth())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(
            orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=(0.01, 0.0, 0.0)
        ),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    if propagator == "coupled_dop853":
        stepper = CoupledDOP853Propagator(dt=DT, rtol=1e-9, atol=1e-12)
    else:
        stepper = CoupledRK4Propagator(dt=DT)
    result = simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
            adcs=adcs,
            obc=obc,
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(
            stepper, tf=STEPS * DT, progress=progress, progress_chunk_steps=7
        ),
        backend=backend,
        resultsformat=ResultsFormat(N=record_every, obc_mode=True),
    )
    samples = result.satellites["sat_000"]
    steps = np.arange(0, STEPS + 1, record_every)
    np.testing.assert_allclose(samples.times_s, steps * DT, rtol=0.0, atol=1e-12)
    mode = samples.fields["obc_mode"]
    assert mode.shape == (steps.size, 1)
    return steps, mode[:, 0]


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("backend", BACKENDS)
@CADENCES
def test_obc_ticks_every_obc_n_steps(
    backend: str,
    propagator: str,
    adcs_every: int,
    obc_every: int,
    record_every: int,
    adcs_modes: bool,
) -> None:
    # 0.01 s is shorter than any OBC period here: one mode per tick. The chain
    # is longer than the run, so the last mode is never reached.
    mode_count = STEPS // obc_every + 2
    steps, mode = _obc_mode(
        backend, propagator, adcs_every, obc_every, record_every, adcs_modes,
        mode_count, 0.01,
    )
    np.testing.assert_array_equal(mode, steps // obc_every)
    # Ticks at steps obc.N, 2 obc.N, ... up to the last row.
    assert mode[-1] == steps[-1] // obc_every


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("backend", BACKENDS)
@CADENCES
def test_after_switches_at_the_first_obc_tick_past_its_duration(
    backend: str,
    propagator: str,
    adcs_every: int,
    obc_every: int,
    record_every: int,
    adcs_modes: bool,
) -> None:
    # 3.5 s = 14 steps: the first OBC tick at or after it is step 15 (3.75 s),
    # for obc.N = 3 and for obc.N = 5. No row is recorded on step 15.
    after_s = 3.5
    switch_step = obc_every * math.ceil(after_s / (obc_every * DT))
    assert switch_step == 15
    steps, mode = _obc_mode(
        backend, propagator, adcs_every, obc_every, record_every, adcs_modes,
        2, after_s,
    )
    np.testing.assert_array_equal(mode, (steps >= switch_step).astype(float))


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_obc_ticks_survive_progress_chunks(backend: str) -> None:
    # progress=True integrates in chunks of 7 steps: the tick count is the same.
    steps, mode = _obc_mode(
        backend, "coupled_dop853", 2, 3, 2, True, STEPS // 3 + 2, 0.01,
        progress=True,
    )
    np.testing.assert_array_equal(mode, steps // 3)
