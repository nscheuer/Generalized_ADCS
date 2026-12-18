"""``MagSpin`` through ``simulate()`` on every backend.

The law is Algorithm 1 of Fisch et al. (IEEE Aerospace Conference, 2026), as
the class documents it, written here in NumPy and applied to that run's own
recorded magnetometer readings and state, so no backend is the reference for
another. With ``h = J w``, target momentum ``h_t`` about the spin axis ``a``,
and ``s`` the target vector in the body frame:

* spin-up, while ``|a - h / h_t| > tol_ss``: ``m_raw = B x (h_t a - h)``;
* pointing, else while ``|s - h / |h|| > tol_p``: ``m_raw = B x (|h| s - h)``;
* otherwise no dipole;

and ``m = m_max tanh(k |m_raw| / h_t) m_raw / |m_raw|``.

Three starts put the run in each branch: a slow tumble (spin-up), the target
spin with the axis 60 degrees off the target (pointing), and the target spin
on the target (no dipole). The three magnetorquers lie along the body axes, so
the commands equal the dipole.
"""

from functools import lru_cache

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, MagSpin
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    NadirGoal,
    TwoVectorGoal,
    VectorGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "split")
STARTS = ("spin_up", "pointing", "on_target")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DT = 0.5
EVERY = 2  # control period in solver steps
TF = 40.0
MAX_DIPOLE = 0.2  # A m^2, per magnetorquer
INERTIA = np.diag((0.002, 0.002, 0.003))
AXIS = np.array([0.0, 0.0, 1.0])
TARGET_MOMENTUM = 7e-4  # N m s: 0.233 rad/s about z
TOL_SS, TOL_P = 0.26, 0.15
GAIN = 2e4  # tanh argument near 0.8, so the command depends on it
TARGET = np.array([0.0, np.sin(np.radians(60.0)), np.cos(np.radians(60.0))])
SPIN = TARGET_MOMENTUM / INERTIA[2, 2]
# Body z along TARGET: the Hamilton matrix of this quaternion takes TARGET to z.
ON_TARGET = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0, 0.0])

# start: (initial attitude, initial rate, branch expected on every row)
START = {
    "spin_up": (IDENTITY, (0.03, -0.02, 0.05), "spin_up"),
    "pointing": (IDENTITY, (0.0, 0.0, SPIN), "pointing"),
    "on_target": (ON_TARGET, (0.0, 0.0, SPIN), "none"),
}


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
            progress=False,
        )
    return CoupledSolver(CoupledRK4Propagator(DT), tf=TF, progress=False)


@lru_cache(maxsize=None)
def _run(start: str, solver_name: str, backend: str) -> dict[str, np.ndarray]:
    return _simulate(start, solver_name, backend, VectorGoal(tuple(TARGET)))


def _simulate(
    start: str,
    solver_name: str,
    backend: str,
    goal: VectorGoal | TwoVectorGoal | NadirGoal,
    *,
    initial_momentum: np.ndarray | None = None,
    spin_axis: np.ndarray = AXIS,
) -> dict[str, np.ndarray]:
    attitude, rate, _ = START[start]
    if initial_momentum is not None:
        rate = tuple(np.linalg.solve(INERTIA, initial_momentum))
    machine = ADCSStateMachine(
        initial="spin",
        modes=[
            ADCSMode(
                "spin",
                goal=goal,
                controller=MagSpin(
                    axis=tuple(spin_axis),
                    target_momentum=TARGET_MOMENTUM,
                    tol_ss=TOL_SS,
                    tol_p=TOL_P,
                    k=GAIN,
                ),
            )
        ],
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=1.3, inertia=INERTIA, panels=[]),
        adcs=ADCSSubsystem(
            magnetorquers=[
                Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
            ],
            sensors=[
                Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-16, np.zeros(3))
            ],
            N=EVERY,
            state_machine=machine,
        ),
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    radius = 6_900_000.0
    speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
    state = State(
        attitude=AttitudeState(orientation=attitude, rates=rate),
        orbit=OrbitalState.from_cartesian(
            position=(radius, 0.0, 0.0),
            velocity=(0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            julian_date=2_461_000.5,
        ),
    )
    return (
        simulate(
            satellite,
            environment,
            DynamicsConfig(forces=[], torques=[]),
            state,
            _solver(solver_name),
            backend=backend,
            seed=4,
            resultsformat=ResultsFormat(
                N=EVERY,
                satellite_attitude=True,
                satellite_rate=True,
                goal_attitude=True,
                magnetometer_reading=True,
                commanded_magnetic_dipole=True,
            ),
            onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", orbit="ideal"),
        )
        .satellites["sat_000"]
        .fields
    )


def _body_from_inertial(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def _expected(fields: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Dipole and branch of the law on each recorded row."""
    field = np.asarray(fields["magnetometer_reading"], dtype=np.float64)
    momentum = np.asarray(fields["satellite_rate"], dtype=np.float64) @ INERTIA.T
    target_body = _body_from_inertial(
        np.asarray(fields["satellite_attitude"], dtype=np.float64)
    ) @ TARGET
    dipole = np.zeros_like(field)
    branches = []
    for row, (b, h, s) in enumerate(zip(field, momentum, target_body)):
        size = np.linalg.norm(h)
        if np.linalg.norm(AXIS - h / TARGET_MOMENTUM) > TOL_SS:
            raw, branch = np.cross(b, TARGET_MOMENTUM * AXIS - h), "spin_up"
        elif np.linalg.norm(s - h / size) > TOL_P:
            raw, branch = np.cross(b, size * s - h), "pointing"
        else:
            branches.append("none")
            continue
        branches.append(branch)
        raw_size = np.linalg.norm(raw)
        dipole[row] = MAX_DIPOLE * np.tanh(GAIN * raw_size / TARGET_MOMENTUM) * raw / raw_size
    return dipole, branches


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("start", STARTS)
def test_commanded_dipole_follows_the_magspin_law(
    start: str, solver_name: str, backend: str
) -> None:
    fields = _run(start, solver_name, backend)
    command = np.asarray(fields["commanded_magnetic_dipole"], dtype=np.float64)
    assert command.shape == (int(round(TF / (DT * EVERY))) + 1, 3)
    expected, branches = _expected(fields)
    # The start holds the run in one branch, well away from the thresholds.
    assert set(branches) == {START[start][2]}
    size = np.linalg.norm(expected, axis=1)
    if start == "on_target":
        assert np.all(command == 0.0)
        return
    # Neither a zero command nor a saturated tanh can pass: the dipole runs
    # between 0.5% and 30% of the limit.
    assert size.min() > 1e-3 * MAX_DIPOLE
    assert 0.2 * MAX_DIPOLE < size.max() < 0.5 * MAX_DIPOLE
    # Same arithmetic on the same recorded numbers: worst seen 6e-17 A m^2.
    np.testing.assert_allclose(command, expected, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_spin_up_moves_the_momentum_toward_the_target_spin(
    solver_name: str, backend: str
) -> None:
    """The momentum error ``e = h_t a - h`` shrinks at every control step.

    In the body frame ``d|e|^2/dt = -2 e . tau + 2 h_t a . (w x h)``. The
    second term is ``(J_y - J_x) w_x w_y``, zero for this body, and the dipole
    ``m`` along ``B x e`` gives ``e . tau = e . (m x B) = |m| |B x e| >= 0``.
    """
    fields = _run("spin_up", solver_name, backend)
    momentum = np.asarray(fields["satellite_rate"], dtype=np.float64) @ INERTIA.T
    error = np.linalg.norm(TARGET_MOMENTUM * AXIS - momentum, axis=1)
    assert np.all(np.diff(error) < 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize(
    "axis,locked",
    [
        ((1.0, 0.0, 0.0), False),
        ((0.0, 1.0, 0.0), True),
        ((0.0, 0.0, -1.0), False),
        ((1.0, -2.0, 3.0), True),
    ],
)
def test_magspin_uses_the_goal_boresight_independently_of_spin_axis(
    backend: str, solver_name: str, axis: tuple[float, float, float], locked: bool
) -> None:
    goal = VectorGoal(TARGET, body_axis=axis, constrain_roll=locked)
    fields = _simulate("pointing", solver_name, backend, goal)
    expected, branches = _expected(fields)
    assert set(branches) == {"pointing"}
    np.testing.assert_allclose(
        fields["commanded_magnetic_dipole"], expected, rtol=1e-9, atol=1e-13
    )
    # The recorded goal retains the requested attitude, including roll.
    bore = np.asarray(axis) / np.linalg.norm(axis)
    dcm = _body_from_inertial(fields["goal_attitude"])
    np.testing.assert_allclose(
        dcm @ TARGET, np.broadcast_to(bore, (len(dcm), 3)), atol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_magspin_tracks_the_primary_two_vector_correspondence(backend: str) -> None:
    goal = TwoVectorGoal((TARGET, (1.0, 0.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    fields = _simulate("pointing", "rk4", backend, goal)
    expected, _ = _expected(fields)
    np.testing.assert_allclose(
        fields["commanded_magnetic_dipole"], expected, rtol=1e-9, atol=1e-13
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_magspin_nadir_uses_the_direction_to_the_body(backend: str) -> None:
    # At t=0 the satellite is on the inertial +X axis with identity attitude.
    # The -X boresight already sees nadir, but the +Z spin momentum must turn.
    goal = NadirGoal(boresight=(-1.0, 0.0, 0.0))
    fields = _simulate("pointing", "rk4", backend, goal)
    field = fields["magnetometer_reading"][0]
    raw = np.cross(field, np.array([-1.0, 0.0, -1.0]))
    size = np.linalg.norm(raw)
    expected = MAX_DIPOLE * np.tanh(GAIN * size) * raw / size
    assert np.linalg.norm(expected) > 1e-3
    np.testing.assert_allclose(
        fields["commanded_magnetic_dipole"][0], expected, rtol=1e-9, atol=1e-13
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("target_angle,pointing", [(0.14, False), (0.43, True)])
def test_magspin_points_angular_momentum_even_when_rate_points_elsewhere(
    backend: str, solver_name: str, target_angle: float, pointing: bool
) -> None:
    # The three directions play distinct roles. Body +Z is the target
    # momentum axis, +Y is the goal boresight, and H is tilted in the XZ plane.
    # With J = diag(2, 2, 3) * 1e-3, H and omega tilt 12.53 and 18.43 degrees.
    h = TARGET_MOMENTUM * np.array([0.2, 0.0, 0.9])
    target = np.array([np.sin(target_angle), 0.0, np.cos(target_angle)])
    goal = VectorGoal(target, body_axis=(0.0, 1.0, 0.0))
    fields = _simulate("pointing", solver_name, backend, goal, initial_momentum=h)
    rate = np.asarray(fields["satellite_rate"][0], dtype=np.float64)
    np.testing.assert_allclose(INERTIA @ rate, h, atol=1e-15)
    assert np.linalg.norm(AXIS - h / TARGET_MOMENTUM) < TOL_SS
    size = np.linalg.norm(h)
    assert bool(np.linalg.norm(target - h / size) > TOL_P) is pointing
    assert (
        bool(np.linalg.norm(target - rate / np.linalg.norm(rate)) > TOL_P)
        is not pointing
    )
    command = fields["commanded_magnetic_dipole"][0]
    if not pointing:
        np.testing.assert_array_equal(command, np.zeros(3))
        return

    # Use the actual momentum magnitude, which differs both from h* and
    # the component of H along the target spin axis.
    raw = np.cross(fields["magnetometer_reading"][0], size * target - h)
    norm = np.linalg.norm(raw)
    expected = MAX_DIPOLE * np.tanh(GAIN * norm / TARGET_MOMENTUM) * raw / norm
    assert np.linalg.norm(expected) > 1e-3
    np.testing.assert_allclose(command, expected, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_magspin_corrects_transverse_momentum_at_target_axial_momentum(
    backend: str,
) -> None:
    # The spin axis is +X. Its momentum component is already correct, and
    # H points at the inertial target. Transverse H still requires spin control.
    axis = np.array([1.0, 0.0, 0.0])
    h = TARGET_MOMENTUM * np.array([1.0, 0.0, 0.4])
    goal = VectorGoal(h / np.linalg.norm(h))
    fields = _simulate(
        "pointing", "rk4", backend, goal, initial_momentum=h, spin_axis=axis
    )
    assert np.dot(axis, h) == TARGET_MOMENTUM
    assert np.linalg.norm(axis - h / TARGET_MOMENTUM) > TOL_SS
    raw = np.cross(fields["magnetometer_reading"][0], TARGET_MOMENTUM * axis - h)
    norm = np.linalg.norm(raw)
    expected = MAX_DIPOLE * np.tanh(GAIN * norm / TARGET_MOMENTUM) * raw / norm
    assert np.linalg.norm(expected) > 1e-3
    np.testing.assert_allclose(
        fields["commanded_magnetic_dipole"][0], expected, rtol=1e-9, atol=1e-13
    )
