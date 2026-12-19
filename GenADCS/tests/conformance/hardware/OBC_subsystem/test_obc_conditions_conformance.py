"""Sun-dependent and estimator-dependent OBC conditions through ``simulate``.

The unit tests inject ``sun_*``, ``in_eclipse``, and ``est_valid`` directly
into the OBC core. These conformance cases drive the same conditions through
the full simulation pipeline on every backend, so the ephemeris fallback (the
C++/Rust backends load the bundled DE421 kernel when an eclipse/Sun-angle
condition is present and the environment carries no ephemeris) and the t=0
estimate seeding are exercised end to end. Expected values are counted by
independent orbital arithmetic, not copied from another backend.
"""

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ACEMonitor,
    ADCSMode,
    ADCSStateMachine,
    EstimatorValid,
    FDIR,
    FDIRTriggered,
    InEclipse,
    Mode,
    Not,
    NoController,
    OBCStateMachine,
    OBCSubsystem,
    RateErrorBelow,
    SunAngleBelow,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

BACKENDS = ("Python", "C", "Rust")

RADIUS = 7_000_000.0
MU = float(Earth().gravitational_parameter)
# One equatorial orbit at RADIUS, sampled at 10 s so both eclipse and sunlight
# occur well inside the run.
DT = 10.0
ORBIT_S = 2.0 * math.pi * math.sqrt(RADIUS**3 / MU)
STEPS = int(math.ceil(ORBIT_S / DT)) + 2


def _run(backend: str, obc: OBCSubsystem, steps: int = STEPS) -> np.ndarray:
    """Recorded OBC mode index of a low equatorial orbit on one backend."""
    adcs = ADCSSubsystem(
        state_machine=ADCSStateMachine(
            initial="idle",
            modes=[ADCSMode("idle", goal=NoGoal(), controller=NoController())],
        ),
        sensors=[Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))],
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-12),
    )
    environment = Environment(planetary_body=Earth())
    speed = math.sqrt(MU / RADIUS)
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    result = simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
            adcs=adcs,
            obc=obc,
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=steps * DT),
        backend=backend,
        onboard_inputs=OnboardInputs(orbit="ideal"),
        resultsformat=ResultsFormat(N=1, obc_mode=True),
    )
    return result.satellites["sat_000"].fields["obc_mode"][:, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_in_eclipse_fires_during_an_equatorial_orbit(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="sunlit",
            modes=[Mode("sunlit"), Mode("eclipse")],
            transitions=[
                Transition("sunlit", "eclipse", InEclipse()),
                Transition("eclipse", "sunlit", Not(InEclipse())),
            ],
        )
    )
    mode = _run(backend, obc)
    # At JD 2461000.5 the Sun sits near (-0.52, -0.78, -0.34) in ECI, so the
    # satellite at (RADIUS, 0, 0) starts inside the umbra; the equatorial orbit
    # then crosses back into sunlight once per revolution.
    assert mode[0] == 1, "satellite starts in the umbra"
    assert np.any(mode == 1), "no eclipse recorded in one full orbit"
    assert np.any(mode == 0), "no sunlight recorded in one full orbit"


@pytest.mark.parametrize("backend", BACKENDS)
def test_in_eclipse_mode_sequence_matches_across_backends(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="sunlit",
            modes=[Mode("sunlit"), Mode("eclipse")],
            transitions=[
                Transition("sunlit", "eclipse", InEclipse()),
                Transition("eclipse", "sunlit", Not(InEclipse())),
            ],
        )
    )
    modes = {name: _run(name, obc) for name in BACKENDS}
    reference = modes["Python"]
    for name, mode in modes.items():
        np.testing.assert_array_equal(mode, reference, err_msg=f"{name} differs")


@pytest.mark.parametrize("backend", BACKENDS)
def test_sun_angle_condition_parity(backend: str) -> None:
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="sunlit",
            modes=[Mode("sunlit"), Mode("eclipse")],
            transitions=[
                Transition("sunlit", "eclipse", SunAngleBelow([0.0, 0.0, 1.0], 170.0))
            ],
        )
    )
    mode = _run(backend, obc)
    # The body +Z boresight makes ~110 deg with the Sun at this epoch, which is
    # below the 170 deg threshold, so the condition fires on the first tick and
    # the (irreversible) transition latches the eclipse mode.
    assert mode[0] == 1, "sun-angle condition never fired on the first tick"
    assert np.all(mode == 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimator_valid_is_true_at_t0(backend: str) -> None:
    # Every backend seeds the estimate before the first OBC tick, so a
    # transition gated on EstimatorValid fires at the very first tick.
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="boot",
            modes=[Mode("boot"), Mode("ops")],
            transitions=[Transition("boot", "ops", EstimatorValid())],
        )
    )
    mode = _run(backend, obc, steps=4)
    assert mode[0] == 1, "estimate is seeded at t=0, so ops must fire immediately"
    assert np.all(mode == 1)


def _run_rate_err(backend: str, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """OBC mode of a wheel-controlled spin-up against a rate goal."""
    # The 10 s orbit-test step spans 5 rad at the target rate and drives
    # the closed loop unstable. Resolve the spin and sample the crossing.
    dt = 0.5
    wheel = ReactionWheel(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        rotational_inertia=1e-3,
        max_torque=2e-2,
        max_momentum=1.0,
    )
    adcs = ADCSSubsystem(
        state_machine=ADCSStateMachine(
            initial="spin_up",
            modes=[
                ADCSMode(
                    "spin_up",
                    goal=QuaternionGoal(IDENTITY, rate=(0.0, 0.0, 0.5)),
                    controller=AttitudeController(
                        feedback=QuaternionPD(
                            kp=1e-3 * np.eye(3), kd=1e-2 * np.eye(3)
                        )
                    ),
                )
            ],
        ),
        sensors=[
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))
        ],
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-12),
        reaction_wheels=[wheel],
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="coast",
            modes=[Mode("coast"), Mode("track")],
            transitions=[Transition("coast", "track", RateErrorBelow(0.1))],
        )
    )
    environment = Environment(planetary_body=Earth())
    speed = math.sqrt(MU / RADIUS)
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=[0.0]),
    )
    result = simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
            adcs=adcs,
            obc=obc,
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=steps * dt),
        backend=backend,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        resultsformat=ResultsFormat(
            N=1, obc_mode=True, satellite_rate=True, satellite_attitude=True, estimated_rate=True
        ),
    )
    sat = result.satellites["sat_000"]
    assert np.isfinite(sat.satellite_attitude).all()
    assert np.isfinite(sat.satellite_rate).all()
    # The OBC runs before the current sample, starting from the zero rate prior.
    assert sat.estimated_rate is not None
    observed = np.vstack((np.zeros(3), sat.estimated_rate[:-1]))
    return sat.fields["obc_mode"][:, 0], observed


@pytest.mark.parametrize("backend", BACKENDS)
def test_rate_error_condition_fires_after_spin_up(backend: str) -> None:
    # The rate goal asks for 0.5 rad/s about Z while the body is coasting at
    # rest, so rate_err starts at 0.5 and the wheel controller spins the body
    # up; once the estimated rate is within 0.1 rad/s of the goal the OBC switches.
    mode, rate = _run_rate_err(backend, steps=160)
    error = np.linalg.norm(rate - np.array([0.0, 0.0, 0.5]), axis=1)
    np.testing.assert_array_equal(mode, np.logical_or.accumulate(error < 0.1))
    assert mode[0] == 0, "rate error starts at 0.5 rad/s, above the 0.1 threshold"
    assert np.any(mode == 1), "spin-up never brought the rate error below threshold"
    assert mode[-1] == 1, "rate error must stay converged after the switch"


def _run_ace(backend: str, duration: float, modes: tuple[str, ...] | None,
             initial: str, steps: int = 10) -> np.ndarray:
    """OBC mode of an uncontrolled satellite held 90 deg off a fixed goal.

    The attitude never moves (no controller), so the attitude control error is
    a constant pi/2 rad — well above the 0.1 rad monitor threshold — for the
    whole run. ``duration`` debounces the trip and ``modes`` scopes the
    monitor to the listed OBC modes.
    """
    goal_q = np.array(
        [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    )
    adcs = ADCSSubsystem(
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[ADCSMode("point", goal=QuaternionGoal(goal_q), controller=NoController())],
        ),
        sensors=[Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))],
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-12),
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial=initial,
            modes=[Mode("slew"), Mode("point"), Mode("safe_mode")],
            transitions=[Transition(initial, "safe_mode", FDIRTriggered("ace"))],
        ),
        fdir=FDIR(
            monitors=[ACEMonitor(0.1, duration=duration, modes=modes)],
            safe_mode="safe_mode",
        ),
    )
    environment = Environment(planetary_body=Earth())
    speed = math.sqrt(MU / RADIUS)
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    result = simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
            adcs=adcs,
            obc=obc,
        ),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=steps * 1.0),
        backend=backend,
        resultsformat=ResultsFormat(N=1, obc_mode=True),
    )
    return result.satellites["sat_000"].fields["obc_mode"][:, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_ace_monitor_debounces_trip(backend: str) -> None:
    # The 5 s debounce window delays the safe-mode command until the error has
    # stayed above the threshold continuously for 5 s.
    mode = _run_ace(backend, duration=5.0, modes=None, initial="point")
    assert np.all(mode[:5] == 1), "debounce window must elapse before safe mode"
    assert mode[5] == 2, "5 s of continuous exceedance must trip the monitor"
    assert np.all(mode[5:] == 2), "safe mode must latch once tripped"


@pytest.mark.parametrize("backend", BACKENDS)
def test_ace_monitor_mode_scope(backend: str) -> None:
    # Scoped to "point": inert while slewing, immediate (duration 0) once pointing.
    mode_slew = _run_ace(backend, duration=0.0, modes=("point",), initial="slew")
    assert np.all(mode_slew == 0), "scoped monitor must stay inert outside its modes"
    mode_point = _run_ace(backend, duration=0.0, modes=("point",), initial="point")
    assert np.all(mode_point == 2), "scoped monitor must trip immediately inside its mode"
