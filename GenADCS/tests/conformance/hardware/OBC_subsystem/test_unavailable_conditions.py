"""An unavailable condition is neither a successful comparison nor its negation."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeQUEST
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEAbove,
    ACEBelow,
    AltitudeAbove,
    CovarianceAbove,
    EstimatorValid,
    GroundStationElevationAbove,
    HoldFor,
    InEclipse,
    InFOV,
    MissionTimeAfter,
    Mode,
    Not,
    OBCSubsystem,
    RateBelow,
    StateMachine,
    Telecommand,
    Transition,
    Trigger,
    Unavailable,
)

INHIBIT = OnboardInputs(on_missing="inhibit")


def _modes(
    backend: str,
    guard: Trigger | list[Transition],
    *,
    command: bool = False,
    inputs: OnboardInputs = INHIBIT,
    replay: bool = False,
) -> np.ndarray:
    # QUEST has no prior and no measurements. In particular the real zero
    # attitude error cannot justify leaving acquisition.
    zero = np.zeros(3)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    track = ADCSMode(
        "track",
        goal=QuaternionGoal(identity),
        estimator=AttitudeQUEST(),
        sensors={"*": False},
    )
    adcs = ADCSSubsystem(
        sensors=[Gyroscope(zero, identity, identity, 1.0, 1e-8 * np.eye(3), zero)],
        state_machine=ADCSStateMachine(initial="track", modes=[track]),
    )
    if isinstance(guard, list):
        transitions = guard
    else:
        transitions = [
            Transition("acquire", "auto", guard),
            Transition("acquire", "manual", Telecommand("override")),
        ]
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="acquire",
            modes=[Mode("acquire"), Mode("auto"), Mode("manual")],
            transitions=transitions,
            timeline=[(0.25, "override")] if command else [],
        )
    )
    orbit = OrbitalState.from_cartesian(
        position=(7e6, 0.0, 0.0), velocity=(0.0, 7500.0, 0.0), julian_date=2_461_000.5
    )
    result = simulate(
        Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc),
        Environment(),
        DynamicsConfig(),
        State(AttitudeState(identity, zero), orbit),
        CoupledSolver(CoupledRK4Propagator(0.25), tf=0.5, progress=False),
        backend=backend,
        onboard_inputs=inputs,
        resultsformat=ResultsFormat(obc_mode=True),
    )
    if replay:
        result = result.rerun(backend=backend)
    return result.satellites["sat_000"].fields["obc_mode"][:, 0]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_missing_orbit_in_compound_visibility(backend: str) -> None:
    sites = InFOV(0.0, 0.0) & GroundStationElevationAbove(0.0, 0.0)
    # Unknown visibility remains unknown under negation. Independent
    # mission time can still decide the expression on a subsequent tick.
    guard = Not(sites) | MissionTimeAfter(0.25)
    np.testing.assert_array_equal(_modes(backend, guard), [0, 1, 1])
    with pytest.raises(ValueError, match="orbit"):
        _modes(backend, guard, inputs=OnboardInputs())


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    ("guard", "expected"),
    [
        (Not(ACEAbove(0.1)), [0, 0, 0]),
        (Not(ACEBelow(0.1)), [0, 0, 0]),
        (Not(CovarianceAbove(1.0)), [0, 0, 0]),
        (HoldFor(Not(ACEAbove(0.1)), 0.25), [0, 0, 0]),
        (Not(HoldFor(ACEAbove(0.1), 0.25)), [0, 0, 0]),
        # True OR unknown and false AND unknown have definite results.
        (ACEAbove(0.1) | MissionTimeAfter(0.25), [0, 1, 1]),
        (Not(MissionTimeAfter(1.0) & ACEAbove(0.1)), [1, 1, 1]),
        # True AND unknown and false OR unknown stay unknown after NOT.
        (Not(MissionTimeAfter(0.0) & ACEAbove(0.1)), [0, 0, 0]),
        (Not(ACEAbove(0.1) | MissionTimeAfter(1.0)), [0, 0, 0]),
    ],
)
def test_unavailable_comparison(backend: str, guard: Trigger, expected: list[int]) -> None:
    np.testing.assert_array_equal(_modes(backend, guard), expected)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_independent_command_can_leave_acquisition(backend: str) -> None:
    np.testing.assert_array_equal(_modes(backend, Not(ACEAbove(0.1)), command=True), [0, 2, 2])


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    ("guard", "signal"),
    [
        (Not(ACEAbove(0.1)), "attitude"),
        (RateBelow(0.1), "angular_rate"),
        (Not(AltitudeAbove(100_000.0)), "orbit"),
        (~InEclipse(), "orbit"),
    ],
)
def test_strict_requires_a_source(backend: str, guard: Trigger, signal: str) -> None:
    with pytest.raises(ValueError, match=signal):
        _modes(backend, guard, inputs=OnboardInputs())


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    ("guard", "inputs", "expected"),
    [
        (ACEBelow(0.1), OnboardInputs(attitude="ideal"), [1, 1, 1]),
        (RateBelow(0.1), OnboardInputs(angular_rate="ideal"), [1, 1, 1]),
        (AltitudeAbove(100_000.0), OnboardInputs(orbit="ideal"), [1, 1, 1]),
        # Ideal feedback does not turn an uninitialized estimator into a valid one.
        (EstimatorValid(), OnboardInputs(attitude="ideal"), [0, 0, 0]),
        # Only an unresolved expression requests the backup mode.
        (Unavailable(ACEAbove(0.1)), OnboardInputs(), [1, 1, 1]),
        (Unavailable(Not(ACEAbove(0.1))), OnboardInputs(), [1, 1, 1]),
        (Unavailable(RateBelow(0.1)), OnboardInputs(), [1, 1, 1]),
        (Unavailable(AltitudeAbove(0.0)), OnboardInputs(), [1, 1, 1]),
        (Unavailable(ACEAbove(0.1)), OnboardInputs(attitude="ideal"), [0, 0, 0]),
        (Unavailable(ACEBelow(0.1)), OnboardInputs(attitude="ideal"), [0, 0, 0]),
        (~Unavailable(ACEBelow(0.1)), OnboardInputs(), [0, 0, 0]),
        (Unavailable(ACEAbove(0.1) | MissionTimeAfter(0.0)), OnboardInputs(), [0, 0, 0]),
        (Unavailable(ACEAbove(0.1) & MissionTimeAfter(1.0)), OnboardInputs(), [0, 0, 0]),
        (HoldFor(Unavailable(ACEAbove(0.1)), 0.25), OnboardInputs(), [0, 1, 1]),
        # An unavailable reading need not decide the compound condition.
        (ACEBelow(0.1) | MissionTimeAfter(0.0), OnboardInputs(), [1, 1, 1]),
        (ACEBelow(0.1) & MissionTimeAfter(1.0), OnboardInputs(), [0, 0, 0]),
    ],
)
def test_strict_accepts_a_definite_decision(
    backend: str, guard: Trigger, inputs: OnboardInputs, expected: list[int]
) -> None:
    np.testing.assert_array_equal(_modes(backend, guard, inputs=inputs), expected)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_strict_recovery_checks_priority_then_declaration_order(backend: str) -> None:
    aligned = ACEBelow(0.1)
    point = Transition("acquire", "auto", aligned)
    recover = Transition("acquire", "manual", Unavailable(aligned))
    first = Transition("acquire", "manual", Unavailable(aligned), priority=1)
    strict = OnboardInputs()
    with pytest.raises(ValueError, match="attitude"):
        _modes(backend, [point, recover], inputs=strict)
    for transitions in ([recover, point], [point, first]):
        np.testing.assert_array_equal(_modes(backend, transitions, inputs=strict), [2, 2, 2])


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_guarded_comparison_can_wait_for_recovery(backend: str) -> None:
    aligned = ACEBelow(0.1)
    point = Transition("acquire", "auto", ~Unavailable(aligned) & aligned)
    recover = Transition("acquire", "manual", HoldFor(Unavailable(aligned), 0.25))
    for transitions in ([point, recover], [recover, point]):
        missing = _modes(backend, transitions, inputs=OnboardInputs())
        available = _modes(backend, transitions, inputs=OnboardInputs(attitude="ideal"))
        np.testing.assert_array_equal(missing, [0, 2, 2])
        np.testing.assert_array_equal(available, [1, 1, 1])


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_replay_missing_reading_recovery(backend: str) -> None:
    guard = HoldFor(Unavailable(ACEAbove(0.1)), 0.25)
    modes = _modes(backend, guard, inputs=OnboardInputs(), replay=True)
    np.testing.assert_array_equal(modes, [0, 1, 1])


def test_unavailable_requires_a_condition() -> None:
    with pytest.raises(TypeError, match="cannot be combined"):
        Unavailable(Telecommand("override"))
