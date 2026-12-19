"""The OBC ``InEclipse`` condition uses one Sun radius on every backend.

The condition is true when the spacecraft is in the Earth's umbra or penumbra.
The edge of the penumbra depends on the Sun's radius. Before this test the
Python control loop used 695,700 km and the C++ and Rust control loops used
696,340 km, so in a band about 30 m wide at a 500 km altitude Python reported
sunlight where C++ and Rust reported eclipse. All three now use the IAU 2015
Resolution B3 nominal solar radius, 695,700 km (arXiv:1510.07674).

The spacecraft is put in the middle of that band and flown along it (parallel
to the edge of the shadow) for one second. The band is found here with the
Python ``eclipse_state`` kernel and the two radii, by bisection on the angle
from the anti-Sun direction; it does not come from a simulation.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    DE421,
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
from GenADCS.backends.python.environment.ephemeris import eclipse_state
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import L2Allocator
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.OBC_subsystem import (
    InEclipse,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

JD = 2_461_000.5
EARTH_RADIUS_M = 6_378_137.0
ORBIT_RADIUS_M = 6_878_137.0
IAU_NOMINAL_SOLAR_RADIUS_M = 695_700_000.0  # IAU 2015 Resolution B3
FORMER_NATIVE_SOLAR_RADIUS_M = 696_340_000.0  # C++ and Rust before the fix
DAY, NIGHT = 0, 1


def _environment() -> Environment:
    return Environment(planetary_body=Earth(), ephemeris=DE421())


def _geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sun position (m) and two unit vectors: to the Sun, and across the shadow."""
    sun = 1000.0 * np.asarray(_environment().ephemeris.position(0, utc_jd_to_tdb_jd(JD)))
    to_sun = sun / np.linalg.norm(sun)
    across = np.cross(to_sun, [0.0, 0.0, 1.0])
    return sun, to_sun, across / np.linalg.norm(across)


def _position(radius: float, angle: float) -> np.ndarray:
    _, to_sun, across = _geometry()
    return radius * (-np.cos(angle) * to_sun + np.sin(angle) * across)


def _penumbra_edge(radius: float, sun_radius: float) -> float:
    """Angle from the anti-Sun direction at which the penumbra ends."""
    sun = _geometry()[0]
    shadowed, lit = 0.0, 0.5 * np.pi
    for _ in range(80):
        middle = 0.5 * (shadowed + lit)
        if eclipse_state(_position(radius, middle), sun, EARTH_RADIUS_M, sun_radius)[0] < 1.0:
            shadowed = middle
        else:
            lit = middle
    return 0.5 * (shadowed + lit)


def _band_centre(radius: float) -> np.ndarray:
    return _position(
        radius,
        0.5
        * (
            _penumbra_edge(radius, IAU_NOMINAL_SOLAR_RADIUS_M)
            + _penumbra_edge(radius, FORMER_NATIVE_SOLAR_RADIUS_M)
        ),
    )


def _satellite() -> Satellite:
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="day",
            modes=[Mode("day"), Mode("night")],
            transitions=[Transition("day", "night", InEclipse())],
        )
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        sensors=[],
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), axis, 1e-3, 0.01, 0.5) for axis in np.eye(3)
        ],
        estimator=None,
        state_machine=ADCSStateMachine(
            initial="hold",
            modes=[
                ADCSMode(
                    "hold",
                    goal=QuaternionGoal(np.array([1.0, 0.0, 0.0, 0.0])),
                    controller=controller,
                )
            ],
        ),
    )
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def _obc_modes(
    backend: str, position: np.ndarray, velocity: np.ndarray, *, radius: float = EARTH_RADIUS_M
) -> list[int]:
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(position), velocity=tuple(velocity), julian_date=JD
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=0.5)),
        tf=1.0,
    )
    environment = _environment()
    environment.planetary_body.reference_radius = radius
    result = simulate(
        _satellite(),
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(N=1, obc_mode=True),
    )
    return np.asarray(result.satellites["sat_000"].obc_mode).ravel().astype(int).tolist()


def test_band_between_the_two_radii_is_tens_of_metres_wide() -> None:
    inner = _penumbra_edge(ORBIT_RADIUS_M, IAU_NOMINAL_SOLAR_RADIUS_M)
    outer = _penumbra_edge(ORBIT_RADIUS_M, FORMER_NATIVE_SOLAR_RADIUS_M)
    # The Sun's angular radius grows by 640 km / 1 au = 4.3e-6 rad, and the
    # penumbra edge turns by about the same angle about the Earth's limb.
    assert 25.0 < ORBIT_RADIUS_M * (outer - inner) < 35.0


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_in_eclipse_fires_on_the_same_tick_on_every_backend(backend: str) -> None:
    sun, to_sun, _ = _geometry()
    centre = _band_centre(ORBIT_RADIUS_M)
    along = _band_centre(ORBIT_RADIUS_M + 1000.0) - centre
    velocity = 7600.0 * along / np.linalg.norm(along)
    outward = centre - (centre @ to_sun) * to_sun
    outward /= np.linalg.norm(outward)

    # The start point separates the two radii: sunlit for the nominal radius,
    # penumbra for the former native one.
    assert eclipse_state(centre, sun, EARTH_RADIUS_M, IAU_NOMINAL_SOLAR_RADIUS_M)[0] == 1.0
    assert eclipse_state(centre, sun, EARTH_RADIUS_M, FORMER_NATIVE_SOLAR_RADIUS_M)[0] < 1.0

    # In the band: sunlit at every recorded tick with the nominal radius. With
    # 696,340 km the condition is true from the first tick.
    assert _obc_modes(backend, centre, velocity) == [DAY, DAY, DAY]
    # A larger occulting body puts that same orbit inside the penumbra.
    # The OBC must use the configured radius even when the Sun is unchanged.
    assert _obc_modes(backend, centre, velocity, radius=EARTH_RADIUS_M + 1000.0) == [NIGHT] * 3
    # 60 m further into the shadow both radii give penumbra.
    assert _obc_modes(backend, centre - 60.0 * outward, velocity)[-1] == NIGHT
    # 60 m further out both radii give sunlight.
    assert _obc_modes(backend, centre + 60.0 * outward, velocity) == [DAY, DAY, DAY]
