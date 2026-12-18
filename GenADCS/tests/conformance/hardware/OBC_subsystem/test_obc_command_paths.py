"""What the OBC commands reaches the ADCS and the thrusters on every backend and solver.

The OBC steps first. The ADCS consumes pending mode and goal commands on its
next tick, including the current tick when both clocks coincide. The expected
values follow from that order and from closed forms.

- An OBC that binds goals to an ADCS without a state machine of its own still
  commands the ADCS: the recorded goal is the bound goal from row 0, and a
  telecommand switches it on its tick. The reaction wheels carry a
  ``QuaternionPD`` controller, which makes the goal the one the ADCS tracks.
- Entering an OBC mode that names the ADCS mode the ADCS is already in drops the
  goal an earlier OBC mode had bound, and the ADCS tracks that mode's own goal.
- A thruster switch from an OBC mode, a telecommand or an ADCS mode reaches the
  thruster on every solver, the split solver included. A thruster at
  ``r = (0, d, 0)`` firing ``F`` along +x gives the body torque
  ``r x F = (0, 0, -d F)``. On a spherical inertia ``J`` the rate then grows as
  ``w_z = -d F t / J`` for as long as the thruster is enabled and stays constant
  after it is switched off.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    GroundStationElevationAbove,
    InFOV,
    L2Allocator,
    MissionTimeAfter,
    Mode,
    Not,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    QuaternionPD,
    ReactionWheel,
    Telecommand,
    Thruster,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.helpers.math.frames import ecef_to_gcrf_matrix

BACKENDS = ("Python", "C", "Rust")
PATHS = ("coupled_rk4", "coupled_dop853", "split")
DT = 0.25
TF = 4.0
SWITCH_S = 2.0
SWITCH_ROW = round(SWITCH_S / DT)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
GOAL_A = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])
GOAL_B = np.array([np.cos(0.2), np.sin(0.2), 0.0, 0.0])
GOAL_DEFAULT = np.array([np.cos(0.3), 0.0, 0.0, np.sin(0.3)])
RADIUS = 6_878_137.0
INERTIA = 0.1
ARM = 0.1  # m
THRUST = 0.01  # N
TORQUE_Z = -ARM * THRUST  # N m, r x F with r = (0, ARM, 0) and F = (THRUST, 0, 0)


def _solver(path: str):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=DT)),
            tf=TF,
            progress=False,
            ignore_thruster_force=True,
        )
    if path == "coupled_dop853":
        propagator = CoupledDOP853Propagator(dt=DT, rtol=1e-11, atol=1e-13)
    else:
        propagator = CoupledRK4Propagator(dt=DT)
    return CoupledSolver(propagator, tf=TF, progress=False)


def _wheels():
    return [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=1e-5,
            max_torque=1.0,
            max_momentum=10.0,
        )
        for axis in np.eye(3)
    ]


def _controller():
    return AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.04),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )


def _run(backend: str, path: str, adcs: ADCSSubsystem, obc: OBCSubsystem | None):
    environment = Environment(planetary_body=Earth())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, 0.6 * speed, 0.8 * speed),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=INERTIA * np.eye(3), panels=[]),
        adcs=adcs,
        obc=obc,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            N=1, goal_attitude=True, satellite_rate=True, adcs_mode=True
        ),
    )
    return result.satellites["sat_000"]


def _goal_rows(sat) -> np.ndarray:
    goal = np.asarray(sat.goal_attitude, dtype=np.float64)
    assert goal.shape == (int(TF / DT) + 1, 4)
    return goal


def _switch_telecommand(first, second, *, switch_s: float = SWITCH_S):
    """OBC with modes x and y and a telecommand x -> y at switch_s."""
    return OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="x",
            modes=[Mode("x", bindings=first), Mode("y", bindings=second)],
            transitions=[Transition("x", "y", Telecommand("GO"))],
        ),
        timeline=[(switch_s, "GO")],
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_goal_binding_reaches_an_adcs_without_a_state_machine(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(reaction_wheels=_wheels(), N=1, controller=_controller())
    obc = _switch_telecommand(
        {"adcs": QuaternionGoal(tuple(GOAL_A))}, {"adcs": QuaternionGoal(tuple(GOAL_B))}
    )
    goal = _goal_rows(_run(backend, path, adcs, obc))

    np.testing.assert_allclose(
        goal[:SWITCH_ROW], np.tile(GOAL_A, (SWITCH_ROW, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        goal[SWITCH_ROW:],
        np.tile(GOAL_B, (len(goal) - SWITCH_ROW, 1)),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("adcs_every", "switch_s"), [(1, SWITCH_S), (1, 0.0), (4, 0.0)]
)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_entering_an_obc_mode_bound_to_the_same_adcs_mode_drops_the_override_goal(
    backend: str, path: str, adcs_every: int, switch_s: float
) -> None:
    adcs = ADCSSubsystem(
        reaction_wheels=_wheels(),
        N=adcs_every,
        state_machine=ADCSStateMachine(
            initial="track",
            modes=[
                ADCSMode(
                    "track",
                    goal=QuaternionGoal(tuple(GOAL_DEFAULT)),
                    controller=_controller(),
                )
            ],
        ),
    )
    obc = _switch_telecommand(
        {"adcs": ("track", QuaternionGoal(tuple(GOAL_A)))},
        {"adcs": "track"},
        switch_s=switch_s,
    )
    goal = _goal_rows(_run(backend, path, adcs, obc))
    expected = np.tile(GOAL_DEFAULT, (len(goal), 1))
    expected[: round(switch_s / DT)] = GOAL_A
    np.testing.assert_allclose(goal, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("goal_only", [False, True], ids=["mode-only", "goal-only"])
@pytest.mark.parametrize("second_s", [DT, 2 * DT], ids=["same-tick", "separate-ticks"])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_two_obc_commands_before_the_next_adcs_tick(
    backend: str, path: str, second_s: float, goal_only: bool
) -> None:
    # The first command sets both the mode and its goal. A later mode command
    # resets the goal, while a later goal alone keeps the pending mode.
    adcs = ADCSSubsystem(
        reaction_wheels=_wheels(),
        N=4,
        state_machine=ADCSStateMachine(
            initial="idle",
            modes=[
                ADCSMode(
                    "idle",
                    goal=QuaternionGoal(tuple(IDENTITY)),
                    controller=_controller(),
                ),
                ADCSMode(
                    "track",
                    goal=QuaternionGoal(tuple(GOAL_DEFAULT)),
                    controller=_controller(),
                ),
            ],
        ),
    )
    second = QuaternionGoal(tuple(GOAL_B)) if goal_only else "track"
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="start",
            modes=[
                Mode("start"),
                Mode("x", bindings={"adcs": ("track", QuaternionGoal(tuple(GOAL_A)))}),
                Mode("y", bindings={"adcs": second}),
            ],
            transitions=[
                Transition("start", "x", Telecommand("A")),
                Transition("x", "y", Telecommand("B")),
            ],
        ),
        timeline=[(DT, "A"), (second_s, "B")],
    )
    sat = _run(backend, path, adcs, obc)
    goal = _goal_rows(sat)
    expected = np.tile(IDENTITY, (len(goal), 1))
    expected[4:] = GOAL_B if goal_only else GOAL_DEFAULT
    np.testing.assert_array_equal(sat.adcs_mode[:, 0], np.arange(len(goal)) >= 4)
    np.testing.assert_allclose(goal, expected, rtol=0, atol=1e-12)


def _thruster(enabled: bool = True) -> Thruster:
    return Thruster(
        position=(0.0, ARM, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=THRUST,
        isp=220.0,
        enabled=enabled,
        name="main",
    )


def _rate_z(sat) -> np.ndarray:
    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    assert rate.shape == (int(TF / DT) + 1, 3)
    np.testing.assert_allclose(rate[:, :2], 0.0, atol=1e-12)
    return rate[:, 2]


def _burn_then_coast(rows: int = int(TF / DT) + 1) -> np.ndarray:
    """w_z when the thruster fires until SWITCH_S and is off afterwards."""
    t = np.arange(rows) * DT
    return TORQUE_Z / INERTIA * np.minimum(t, SWITCH_S)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_mode_thruster_switch_at_t0_keeps_the_thruster_off(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1)
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="coast",
            modes=[Mode("coast", bindings={"actuators": {"main": False}})],
            transitions=[],
        ),
    )
    np.testing.assert_allclose(_rate_z(_run(backend, path, adcs, obc)), 0.0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_misspelled_actuator_binding_warns_and_leaves_thruster_on(backend: str) -> None:
    mode = Mode("coast", bindings={"actuator": {"main": False}, "payload": {"camera": False}})
    mission = OBCStateMachine(initial="coast", modes=[mode], transitions=[])
    obc = OBCSubsystem(N=1, state_machine=mission)
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1)
    for _ in range(2):
        with pytest.warns(UserWarning, match="coast.*'actuator'.*'actuators'") as seen:
            sat = _run(backend, "coupled_rk4", adcs, obc)
        assert sum("ignores binding" in str(item.message) for item in seen) == 1
        np.testing.assert_allclose(_rate_z(sat)[-1], TORQUE_Z / INERTIA * TF, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_submode_inherits_parent_mask_while_setting_goal(backend: str) -> None:
    child = Mode("point", bindings={"adcs": QuaternionGoal(tuple(GOAL_A))})
    parent = Mode(
        "coast",
        submodes=[child],
        initial_submode="point",
        bindings={"actuators": {"main": False}},
    )
    mission = OBCStateMachine(initial="coast", modes=[parent], transitions=[])
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1, controller=_controller())
    sat = _run(backend, "coupled_rk4", adcs, OBCSubsystem(N=1, state_machine=mission))
    np.testing.assert_allclose(_rate_z(sat), 0.0, atol=1e-12)
    np.testing.assert_allclose(_goal_rows(sat)[0], GOAL_A, atol=1e-12)


@pytest.mark.parametrize("enable", [False, True], ids=["inherit-off", "explicit-on"])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_t0_transition_preserves_or_overrides_initial_thruster_mask(
    backend: str, path: str, enable: bool
) -> None:
    adcs = ADCSSubsystem(thrusters=[_thruster(enabled=not enable)], N=1)
    obc = _switch_telecommand(
        {"actuators": {"main": False}},
        {"actuators": {"main": True}} if enable else {},
        switch_s=0.0,
    )
    rate = _rate_z(_run(backend, path, adcs, obc))
    expected = TORQUE_Z / INERTIA * np.arange(len(rate)) * DT if enable else 0.0
    np.testing.assert_allclose(rate, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_telecommand_thruster_switch_stops_the_torque(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1)
    obc = _switch_telecommand({}, {"actuators": {"main": False}})
    np.testing.assert_allclose(
        _rate_z(_run(backend, path, adcs, obc)), _burn_then_coast(), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_adcs_mode_thruster_switch_stops_the_torque(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(
        thrusters=[_thruster()],
        N=1,
        state_machine=ADCSStateMachine(
            initial="burn",
            modes=[ADCSMode("burn"), ADCSMode("coast", actuators={"main": False})],
            timeline=[(SWITCH_S, "coast")],
        ),
    )
    np.testing.assert_allclose(
        _rate_z(_run(backend, path, adcs, None)), _burn_then_coast(), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("condition", ["direct", "and", "or", "not", "exit"])
def test_fov_goal_override_is_only_for_a_direct_trigger(
    backend: str, path: str, condition: str
) -> None:
    # At this epoch the satellite starts near 0 N, 60 W. The second point
    # is on the far side of Earth. All five triggers fire on the initial tick.
    override = QuaternionGoal(tuple(GOAL_A))
    near = InFOV(0, -61, max_off_nadir_deg=70, goal=override)
    far = InFOV(0, 119, max_off_nadir_deg=70, goal=override)
    trigger = {
        "direct": near,
        "and": near & MissionTimeAfter(0),
        "or": near | MissionTimeAfter(100),
        "not": Not(far),
        "exit": ~far,
    }[condition]
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="x",
            modes=[
                Mode("x", bindings={"adcs": QuaternionGoal(tuple(GOAL_DEFAULT))}),
                Mode("y", bindings={"adcs": QuaternionGoal(tuple(GOAL_B))}),
            ],
            transitions=[Transition("x", "y", trigger)],
        ),
    )
    adcs = ADCSSubsystem(reaction_wheels=_wheels(), N=1, controller=_controller())
    goal = _goal_rows(_run(backend, path, adcs, obc))
    expected = GOAL_A if condition == "direct" else GOAL_B
    np.testing.assert_allclose(goal, np.tile(expected, (len(goal), 1)), atol=1e-12, rtol=0)


_FOV_EPOCH = 2_461_000.5


def _run_fov(
    backend: str,
    nested: bool,
    point: InFOV | GroundStationElevationAbove,
    position: np.ndarray,
    velocity: np.ndarray,
    tf: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    # Both input vectors use the ECEF basis at the initial tick. Velocity is inertial.
    rotation = ecef_to_gcrf_matrix(_FOV_EPOCH, _FOV_EPOCH)
    state = State(
        AttitudeState(orientation=IDENTITY, rates=np.zeros(3)),
        OrbitalState.from_cartesian(rotation @ position, rotation @ velocity, _FOV_EPOCH),
    )
    trigger = point & MissionTimeAfter(0.0) if nested else point
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="off",
            modes=[Mode("off"), Mode("on")],
            transitions=[Transition("off", "on", trigger)],
        )
    )
    result = simulate(
        Satellite(SatelliteGeometry(10.0, INERTIA * np.eye(3)), obc=obc),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=tf, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(orbit="ideal"),
        resultsformat=ResultsFormat(obc_mode=True, satellite_position=True),
    )
    fields = result.satellites["sat_000"].fields
    return fields["obc_mode"][:, 0], fields["satellite_position"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_in_fov_fires_on_the_first_visible_tick(backend: str, nested: bool) -> None:
    # Climbing brings the site into view sooner than a fixed-radius estimate predicts.
    angle = np.deg2rad(30.0)
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    east = np.array([-np.sin(angle), np.cos(angle), 0.0])
    point = InFOV(0.0, 0.0, max_off_nadir_deg=70.0)
    mode, positions = _run_fov(
        backend, nested, point, 7e6 * radial, 2000.0 * radial - 9700.0 * east, tf=60.0
    )
    # At (0°, 0°) visibility starts above the equatorial tangent plane.
    times = _FOV_EPOCH + np.arange(len(positions)) / 86400.0
    up = np.array([ecef_to_gcrf_matrix(t, t)[:, 0] for t in times])
    lines = positions - 6_378_137.0 * up
    visible = np.sum(lines * up, axis=1) >= 0.0
    cos_off = np.sum(lines * positions, axis=1) / (
        np.linalg.norm(lines, axis=1) * np.linalg.norm(positions, axis=1)
    )
    expected = np.flatnonzero(visible & (cos_off >= np.cos(np.deg2rad(70.0))))
    assert expected[0] == 48
    assert np.flatnonzero(mode)[0] == expected[0]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize(
    "height_km, elevation, heading, limit, visible",
    [
        pytest.param(0.0, 0.1, 1, 70.0, True, id="surface-north"),
        pytest.param(0.0, 0.0, 1, 70.0, True, id="tangent"),
        pytest.param(-0.4, 10.0, 1, 70.0, True, id="below-datum"),
        pytest.param(0.0, -0.1, -1, 70.0, False, id="surface-south"),
        pytest.param(1.0, -0.5, 1, 70.0, False, id="below-local-horizontal"),
        pytest.param(1.0, 0.1, 1, 70.0, True, id="above-local-horizontal"),
        pytest.param(1.0, 0.1, 1, 65.0, False, id="outside-cone"),
    ],
)
def test_in_fov_requires_local_horizon_and_off_nadir_cone(
    backend: str,
    nested: bool,
    height_km: float,
    elevation: float,
    heading: int,
    limit: float,
    visible: bool,
) -> None:
    # Construct the line of sight in the local north/up basis at 45°N, 0°E.
    # At 1 km, the -0.5° ray clears Earth but is below the local horizontal.
    # At +0.1° the off-nadir angle is about 68.65°, between 65° and 70°.
    up = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    north = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
    e2 = 1.0 - (1.0 - 1.0 / 298.257223563) ** 2
    radius = 6_378_137.0 / np.sqrt(1.0 - 0.5 * e2)
    site = radius * up * [1.0, 1.0, 1.0 - e2] + 1000.0 * height_km * up
    el = np.deg2rad(elevation)
    position = site + 2_500_000.0 * (heading * np.cos(el) * north + np.sin(el) * up)
    point = InFOV(45.0, 0.0, alt_km=height_km, max_off_nadir_deg=limit)
    mode, _ = _run_fov(backend, nested, point, position, np.array([0.0, 7600.0, 0.0]))
    assert mode[0] == visible


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_in_fov_rejects_coincident_points(backend: str, nested: bool) -> None:
    point = InFOV(0.0, 0.0, alt_km=500.0, max_off_nadir_deg=90.0)
    position = np.array([6_878_137.0, 0.0, 0.0])
    with np.errstate(invalid="raise", divide="raise"):
        mode, _ = _run_fov(backend, nested, point, position, np.array([0.0, 7600.0, 0.0]))
    assert mode[0] == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_cone_and_elevation_resolve_near_zenith(backend: str) -> None:
    # At the equator a 500 km vertical and 2 cm horizontal offset make the
    # zenith angle 2.29 microdegrees and the off-nadir angle 2.13 microdegrees.
    position = np.array([6_878_137.0, 0.02, 0.0])
    velocity = np.array([0.0, 7600.0, 0.0])
    for trigger in (
        InFOV(0.0, 0.0, max_off_nadir_deg=1e-6),
        GroundStationElevationAbove(0.0, 0.0, min_el_deg=90.0 - 1e-6),
    ):
        mode, _ = _run_fov(backend, False, trigger, position, velocity)
        assert mode[0] == 0
