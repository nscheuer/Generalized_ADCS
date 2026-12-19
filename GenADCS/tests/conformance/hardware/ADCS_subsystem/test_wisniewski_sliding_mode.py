"""``Wisniewski`` is the sliding-mode law of GenADCS 0.2.2 on every backend.

The expected command is written here from the 0.2.2 source
(``ADCS/controller/mtq_wisniewski.py``), in 0.2.2's own conventions, and no
GenADCS 3.0 code is used to compute it. 0.2.2 stored the body-to-inertial
quaternion; 3.0 stores ``q_body_from_gcrf``, its conjugate. With ``q`` and the
reference ``q_ref`` both body-to-inertial, 0.2.2 computes

- ``q_err = q_ref^-1 (x) q`` (negated if its scalar is negative), ``e = vec(q_err)``;
- ``w_err = w - w_ref`` (body frame);
- ``s = J w_err + Lq e``;
- ``de/dt = rows 1..3 of 0.5 W(q_err) w_err`` with
  ``W(q) = [-q_v^T; q_0 I + [q_v x]]`` and ``q_0 = sqrt(max(0, 1 - |e|^2))``;
- ``tau = w x (J w + h) + J (w x w_err) - Lq de/dt - Ls s``;
- ``m = (B x tau) / |B|^2``.

In 3.0 the gyroscopic term ``w x (J w + h)`` is added only with
``gyro_compensation=True`` (off by default, issue #777), and each
magnetorquer is limited on its own (0.2.2 scaled the whole dipole).
"""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, Wisniewski, WisniewskiPD
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor import Sensor

BACKENDS = ("Python", "C", "Rust")
APIS = ("python", "cpp", "rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
CONJ = np.array([1.0, -1.0, -1.0, -1.0])
DT = 0.5
POSITION = np.array([6_900_000.0, 0.0, 0.0])
EPOCH = 2_461_000.5
WHEEL_AXIS = np.array([0.36, 0.48, 0.8])


# ---------------------------------------------------------------------------
# The 0.2.2 law, written out independently
# ---------------------------------------------------------------------------


def _quat_mult(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.array(
        [
            p[0] * q[0] - p[1:] @ q[1:],
            *(p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:])),
        ]
    )


def _wmat(q: np.ndarray) -> np.ndarray:
    qv = q[1:4]
    skew = np.array([[0.0, -qv[2], qv[1]], [qv[2], 0.0, -qv[0]], [-qv[1], qv[0], 0.0]])
    return np.vstack([-qv, q[0] * np.eye(3) + skew])


def law_022(
    q_i2b: np.ndarray,
    w: np.ndarray,
    goal_i2b: np.ndarray,
    w_ref: np.ndarray,
    inertia: np.ndarray,
    lambda_s: np.ndarray,
    lambda_q: np.ndarray,
    field: np.ndarray,
    h_wheels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(tau, m)`` of 0.2.2 ``MTQ_Wisniewski.find_u`` before saturation.

    ``h_wheels=None`` leaves out the gyroscopic term, as 3.0 does by default.
    """
    q = q_i2b * CONJ  # body to inertial, as 0.2.2 stored it
    q_ref = goal_i2b * CONJ
    q_err = _quat_mult(q_ref * CONJ, q)
    if q_err[0] < 0.0:
        q_err = -q_err
    e = q_err[1:4]
    w_err = w - w_ref
    s = inertia @ w_err + lambda_q @ e
    q_err_full = np.hstack(([np.sqrt(max(0.0, 1.0 - e @ e))], e))
    q_err_dot = 0.5 * w_err @ _wmat(q_err_full).T
    tau = inertia @ np.cross(w, w_err) - lambda_q @ q_err_dot[1:4] - lambda_s @ s
    if h_wheels is not None:
        tau = tau + np.cross(w, inertia @ w + h_wheels)
    return tau, np.cross(field, tau) / (field @ field)


# ---------------------------------------------------------------------------
# One control tick on a backend
# ---------------------------------------------------------------------------


def _tick(
    backend: str,
    controller: Any,
    *,
    q0: np.ndarray,
    rate: np.ndarray,
    goal: np.ndarray = IDENTITY,
    goal_rate: np.ndarray | None = None,
    inertia: np.ndarray | None = None,
    momentum: float = 0.0,
    limit: float = 100.0,
    field: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run one tick; return the first recorded reading, dipole and torque request."""
    if inertia is None:
        inertia = np.diag((0.08, 0.06, 0.03))
    model = IGRF14()
    # A fixed bias can force a chosen first reading in the body frame.
    bias = np.zeros(3)
    if field is not None:
        bias = field - _inertial_to_body(q0) @ model.field_inertial_tesla(POSITION, EPOCH)
    sensor = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-36 * np.eye(3), bias)
    wheel = ReactionWheel((0.0, 0.0, 0.0), tuple(WHEEL_AXIS), 1e-5, 1e-3, 0.05)
    mode = ADCSMode(
        name="track",
        controller=controller,
        goal=QuaternionGoal(goal, np.zeros(3) if goal_rate is None else goal_rate),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=[wheel],
        magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(axis), limit) for axis in np.eye(3)],
        sensors=[cast(Sensor, sensor)],
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    state = State(
        AttitudeState(q0, rate),
        OrbitalState.from_cartesian(POSITION, (0.0, 7500.0, 0.0), EPOCH),
        WheelMomentumState(wheel_momentum=[momentum]),
    )
    fields = (
        simulate(
            Satellite(SatelliteGeometry(mass=6.0, inertia=inertia), adcs),
            Environment(planetary_body=Earth(), magnetic_field=model),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(CoupledRK4Propagator(dt=DT), tf=DT, progress=False),
            backend=backend,
            onboard_inputs=OnboardInputs(
                attitude="ideal",
                angular_rate="ideal",
                wheel_momentum="ideal" if controller.gyro_compensation else None,
            ),
            resultsformat=ResultsFormat(
                N=1,
                magnetometer_reading=True,
                commanded_magnetic_dipole=True,
                reference_torque=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    return {
        "field": np.asarray(fields["magnetometer_reading"][0], dtype=np.float64).reshape(3),
        "dipole": np.asarray(fields["commanded_magnetic_dipole"][0], dtype=np.float64),
        "torque": np.asarray(fields["reference_torque"][0], dtype=np.float64),
    }


def _inertial_to_body(q: np.ndarray) -> np.ndarray:
    """The rotation matrix of the Hamilton quaternion ``q_body_from_gcrf``."""
    w, x, y, z = q
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _unit_quaternion(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def _random_case(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    return {
        "q0": _unit_quaternion(rng),
        "goal": _unit_quaternion(rng),
        "rate": rng.uniform(-0.05, 0.05, 3),
        "goal_rate": rng.uniform(-0.02, 0.02, 3),
        "inertia": 0.02 * (a @ a.T) + np.diag((0.08, 0.06, 0.03)),
        # Full, unsymmetric gains exercise every matrix product.
        "lambda_s": 0.01 * (np.eye(3) + 0.3 * rng.normal(size=(3, 3))),
        "lambda_q": 0.003 * (np.eye(3) + 0.3 * rng.normal(size=(3, 3))),
        "momentum": float(rng.uniform(-0.01, 0.01)),
    }


# ---------------------------------------------------------------------------
# (a) Random states against the 0.2.2 formula
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("compensate", (False, True), ids=("plain", "gyro"))
@pytest.mark.parametrize("seed", range(6))
def test_random_states_match_the_022_law(backend: str, compensate: bool, seed: int) -> None:
    case = _random_case(seed)
    controller = Wisniewski(case["lambda_s"], case["lambda_q"], gyro_compensation=compensate)
    run = _tick(
        backend,
        controller,
        q0=case["q0"],
        rate=case["rate"],
        goal=case["goal"],
        goal_rate=case["goal_rate"],
        inertia=case["inertia"],
        momentum=case["momentum"],
    )
    h_wheels = case["momentum"] * WHEEL_AXIS if compensate else None
    tau, dipole = law_022(
        case["q0"],
        case["rate"],
        case["goal"],
        case["goal_rate"],
        case["inertia"],
        case["lambda_s"],
        case["lambda_q"],
        run["field"],
        h_wheels,
    )
    assert np.abs(dipole).max() < 50.0  # far from the 100 A m^2 limit
    assert np.linalg.norm(dipole) > 1e-3
    np.testing.assert_allclose(run["dipole"], dipole, rtol=0.0, atol=1e-12 * np.linalg.norm(dipole))
    # The torque request is reported in N m, including the part along B.
    np.testing.assert_allclose(run["torque"], tau, rtol=0.0, atol=1e-12 * np.linalg.norm(tau))


# ---------------------------------------------------------------------------
# (b) Signs and directions in closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_attitude_error_at_rest_gives_restoring_torque(backend: str) -> None:
    """At rest 60 degrees about x from the goal, ``e = (-1/2, 0, 0)``.

    Then ``s = Lq e`` and ``de/dt = 0``, so ``tau = -Ls Lq e = (2.5e-5, 0, 0)``
    for ``Ls = 0.01`` and ``Lq = 0.005``: the same sign as Lovera's ``-Kp e``.
    """
    q0 = np.array([np.sqrt(3.0) / 2.0, 0.5, 0.0, 0.0])
    field = np.array([0.0, 3e-5, 4e-5])
    run = _tick(backend, Wisniewski(0.01, 0.005), q0=q0, rate=np.zeros(3), field=field)
    np.testing.assert_allclose(run["field"], field, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(run["torque"], [2.5e-5, 0.0, 0.0], atol=1e-18, rtol=0.0)
    np.testing.assert_allclose(
        run["dipole"], np.cross(field, [2.5e-5, 0.0, 0.0]) / 2.5e-9, rtol=1e-12, atol=0.0
    )
    # Mirrored attitude, mirrored torque.
    mirrored = _tick(backend, Wisniewski(0.01, 0.005), q0=q0 * CONJ, rate=np.zeros(3), field=field)
    np.testing.assert_allclose(mirrored["torque"], [-2.5e-5, 0.0, 0.0], atol=1e-18, rtol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rate_at_the_goal_attitude_is_damped(backend: str) -> None:
    """At the goal with rate ``w`` about z: ``e = 0`` and ``de/dt = w / 2``.

    ``tau = J (w x w) - Lq w / 2 - Ls J w = -(Lq / 2 + Ls J) w``, opposing ``w``.
    """
    inertia = np.diag((0.08, 0.06, 0.03))
    rate = np.array([0.0, 0.0, 0.02])
    field = np.array([4e-5, 0.0, 0.0])
    run = _tick(
        backend, Wisniewski(0.1, 0.002), q0=IDENTITY, rate=rate, inertia=inertia, field=field
    )
    expected = -(0.002 / 2.0 + 0.1 * 0.03) * rate
    np.testing.assert_allclose(run["torque"], expected, atol=1e-18, rtol=0.0)
    # m = B x tau / |B|^2 = (4e-5 x) x (-8e-5 z) / 1.6e-9 = 2 y.
    np.testing.assert_allclose(run["dipole"], [0.0, 2.0, 0.0], rtol=1e-12, atol=1e-12)
    # The rods deliver m x B = tau here (tau is perpendicular to B).
    np.testing.assert_allclose(np.cross(run["dipole"], field), expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_frame_term_follows_the_022_sign(backend: str) -> None:
    """With a goal rate the term ``J (w x w_err)`` is present and signed as in 0.2.2."""
    inertia = np.diag((0.08, 0.06, 0.03))
    rate = np.array([0.02, 0.0, 0.0])
    goal_rate = np.array([0.0, 0.01, 0.0])
    field = np.array([0.0, 0.0, 4e-5])
    lambda_s, lambda_q = 0.0, 0.0  # leave only the frame term
    run = _tick(
        backend,
        Wisniewski(lambda_s, lambda_q),
        q0=IDENTITY,
        rate=rate,
        goal_rate=goal_rate,
        inertia=inertia,
        field=field,
    )
    # w x (w - w_ref) = (0.02, 0, 0) x (0.02, -0.01, 0) = (0, 0, -2e-4).
    np.testing.assert_allclose(run["torque"], inertia @ [0.0, 0.0, -2e-4], atol=1e-20, rtol=0.0)


# ---------------------------------------------------------------------------
# (c) gyro_compensation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_gyro_compensation_adds_exactly_the_gyroscopic_torque(backend: str) -> None:
    inertia = np.diag((0.02, 0.03, 0.04))
    rate = np.array([0.01, 0.02, 0.03])
    q0 = np.array([np.cos(0.2), 0.0, np.sin(0.2), 0.0])
    field = np.array([1e-5, -2e-5, 3e-5])
    momentum = 1e-3

    def run(controller: Wisniewski, wheel: float = momentum) -> dict[str, np.ndarray]:
        return _tick(
            backend, controller, q0=q0, rate=rate, inertia=inertia, momentum=wheel, field=field
        )

    off = run(Wisniewski(0.01, 0.003))
    default = run(Wisniewski(0.01, 0.003, gyro_compensation=False))
    on = run(Wisniewski(0.01, 0.003, gyro_compensation=True))
    np.testing.assert_array_equal(default["dipole"], off["dipole"])
    gyro = np.cross(rate, inertia @ rate + momentum * WHEEL_AXIS)
    np.testing.assert_allclose(on["torque"] - off["torque"], gyro, atol=1e-18, rtol=0.0)
    np.testing.assert_allclose(
        on["dipole"] - off["dipole"], np.cross(field, gyro) / (field @ field), atol=1e-12, rtol=0.0
    )
    # No wheel momentum: only w x (J w).
    still = run(Wisniewski(0.01, 0.003, gyro_compensation=True), 0.0)
    plain = run(Wisniewski(0.01, 0.003), 0.0)
    np.testing.assert_allclose(
        still["torque"] - plain["torque"], np.cross(rate, inertia @ rate), atol=1e-18, rtol=0.0
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_magnetorquer_is_limited_on_its_own(backend: str) -> None:
    """3.0 clips each rod (0.2.2 scaled the whole dipole down)."""
    q0 = np.array([np.sqrt(3.0) / 2.0, 0.5, 0.0, 0.0])
    field = np.array([0.0, 3e-5, 4e-5])
    free = _tick(backend, Wisniewski(0.01, 0.005), q0=q0, rate=np.zeros(3), field=field)
    limit = 0.5 * np.abs(free["dipole"]).max()
    clipped = _tick(
        backend, Wisniewski(0.01, 0.005), q0=q0, rate=np.zeros(3), field=field, limit=limit
    )
    np.testing.assert_allclose(
        clipped["dipole"], np.clip(free["dipole"], -limit, limit), atol=1e-15
    )
    np.testing.assert_array_equal(clipped["torque"], free["torque"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_field_commands_nothing(backend: str) -> None:
    run = _tick(
        backend,
        Wisniewski(0.01, 0.005, True),
        q0=np.array([0.8, 0.6, 0.0, 0.0]),
        rate=np.array([0.01, 0.0, 0.0]),
        field=np.zeros(3),
    )
    np.testing.assert_array_equal(run["dipole"], np.zeros(3))
    assert np.isnan(run["torque"]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_gain_edits_before_simulation_reach_the_first_command(backend: str) -> None:
    """A parameter sweep can assign lambda_s and edit a lambda_q vector in place."""
    gains = np.zeros(3)
    controller = Wisniewski(lambda_s=1.0, lambda_q=gains)
    controller.lambda_s = 0.01
    gains[:] = (0.004, 0.005, 0.006)
    q0 = np.array([np.sqrt(3.0) / 2.0, 0.5, 0.0, 0.0])
    run = _tick(backend, controller, q0=q0, rate=np.zeros(3))
    np.testing.assert_allclose(run["torque"], [0.01 * 0.004 * 0.5, 0.0, 0.0], atol=1e-18, rtol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("lambda_s", "lambda_q", "s_matrix", "q_matrix"),
    [
        (0.01, 0.005, 0.01 * np.eye(3), 0.005 * np.eye(3)),
        (
            [0.01, 0.02, 0.03],
            (0.004, 0.005, 0.006),
            np.diag((0.01, 0.02, 0.03)),
            np.diag((0.004, 0.005, 0.006)),
        ),
        (
            [[0.01, 0.002, 0.0], [0.0, 0.02, 0.0], [-0.001, 0.0, 0.03]],
            np.array([[0.004, 0.0, 0.001], [0.0, 0.005, 0.0], [0.0, 0.0, 0.006]]),
            np.array([[0.01, 0.002, 0.0], [0.0, 0.02, 0.0], [-0.001, 0.0, 0.03]]),
            np.array([[0.004, 0.0, 0.001], [0.0, 0.005, 0.0], [0.0, 0.0, 0.006]]),
        ),
    ],
    ids=("scalar", "vector", "matrix"),
)
def test_gain_forms(
    backend: str, lambda_s: Any, lambda_q: Any, s_matrix: np.ndarray, q_matrix: np.ndarray
) -> None:
    case = _random_case(11)
    run = _tick(
        backend,
        Wisniewski(lambda_s, lambda_q),
        q0=case["q0"],
        rate=case["rate"],
        goal=case["goal"],
        goal_rate=case["goal_rate"],
        inertia=case["inertia"],
    )
    _, dipole = law_022(
        case["q0"],
        case["rate"],
        case["goal"],
        case["goal_rate"],
        case["inertia"],
        s_matrix,
        q_matrix,
        run["field"],
        None,
    )
    np.testing.assert_allclose(run["dipole"], dipole, rtol=0.0, atol=1e-12 * np.linalg.norm(dipole))


# ---------------------------------------------------------------------------
# (d) Arguments
# ---------------------------------------------------------------------------


def _api(name: str) -> Any:
    return import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem")


@pytest.mark.parametrize("name", APIS)
def test_pd_arguments_point_to_wisniewski_pd(name: str) -> None:
    api = _api(name)
    for kwargs in ({"kp": 1.0, "kd": 2.0}, {"kp": 1.0}, {"lambda_s": 1.0, "kd": 2.0}):
        with pytest.raises(TypeError, match=r"lambda_s.*lambda_q.*WisniewskiPD"):
            api.Wisniewski(**kwargs)
    pd = api.WisniewskiPD(kp=1.0, kd=2.0)
    kp, kd = pd.to_matrices() if hasattr(pd, "to_matrices") else (pd.kp, pd.kd)
    np.testing.assert_array_equal(kp, np.eye(3))
    np.testing.assert_array_equal(kd, 2.0 * np.eye(3))


@pytest.mark.parametrize("name", APIS)
def test_constructor_arguments(name: str) -> None:
    api = _api(name)
    law = api.Wisniewski(lambda_s=0.01, lambda_q=[1.0, 2.0, 3.0])
    assert law.gyro_compensation is False
    to_matrices = getattr(law, "to_matrices", None)
    s_mat, q_mat = to_matrices() if to_matrices else (law.lambda_s, law.lambda_q)
    np.testing.assert_array_equal(s_mat, 0.01 * np.eye(3))
    np.testing.assert_array_equal(q_mat, np.diag((1.0, 2.0, 3.0)))
    assert api.Wisniewski(0.01, 0.02, True).gyro_compensation is True
    with pytest.raises(TypeError):
        api.Wisniewski(0.01)
    with pytest.raises(TypeError):
        api.Wisniewski(0.01, 0.02, gyro_compensation="False")
    with pytest.raises(TypeError):
        api.Wisniewski(0.01, 0.02, gain=3.0)
    with pytest.raises(ValueError, match="lambda_s must be"):
        api.Wisniewski(np.nan, 0.02)
    with pytest.raises(ValueError, match="lambda_q must be"):
        api.Wisniewski(0.01, [1.0, 2.0])
    with pytest.raises(ValueError, match="Magnetometer"):
        law.validate_sensors([])


# ---------------------------------------------------------------------------
# Saved runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_saved_settings_round_trip(backend: str) -> None:
    codec = import_module("GenADCS.backends.shared.simulationresult.configuration.satellite_codec")
    cls = codec.resolve(backend, "Wisniewski")
    ctx = codec._Context(backend)
    law = cls(np.diag((0.01, 0.02, 0.03)), 0.004, gyro_compensation=True)
    saved = codec.encode_value(law, ctx)
    assert set(saved["config"]) == {"lambda_s", "lambda_q", "gyro_compensation"}
    loaded = codec.decode_value(saved, ctx)
    assert type(loaded) is cls and loaded.gyro_compensation is True
    s_mat, q_mat = (
        loaded.to_matrices()
        if hasattr(loaded, "to_matrices")
        else (loaded.lambda_s, loaded.lambda_q)
    )
    np.testing.assert_array_equal(s_mat, np.diag((0.01, 0.02, 0.03)))
    np.testing.assert_array_equal(q_mat, 0.004 * np.eye(3))
    saved["config"].pop("gyro_compensation")
    assert codec.decode_value(saved, ctx).gyro_compensation is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_runs_saved_with_the_pd_law_load_as_wisniewski_pd(backend: str) -> None:
    """Before the 0.2.2 law came back, ``Wisniewski`` was the PD law with kp and kd."""
    codec = import_module("GenADCS.backends.shared.simulationresult.configuration.satellite_codec")
    ctx = codec._Context(backend)
    saved = codec.encode_value(codec.resolve(backend, "WisniewskiPD")(0.2, 4.0, True), ctx)
    saved["name"] = "Wisniewski"
    loaded = codec.decode_value(saved, ctx)
    assert type(loaded) is codec.resolve(backend, "WisniewskiPD")
    assert loaded.gyro_compensation is True
    kp, kd = loaded.to_matrices() if hasattr(loaded, "to_matrices") else (loaded.kp, loaded.kd)
    np.testing.assert_array_equal(kp, 0.2 * np.eye(3))
    np.testing.assert_array_equal(kd, 4.0 * np.eye(3))


# ---------------------------------------------------------------------------
# (e) Closed loop
# ---------------------------------------------------------------------------


def _closed_loop(
    backend: str, inertia: np.ndarray, q0: np.ndarray, rate: np.ndarray, mode: ADCSMode, tf: float
) -> Any:
    """IGRF field, 7000 km circular orbit inclined 45 degrees, 1 A m^2 rods."""
    magnetometer = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-18 * np.eye(3), np.zeros(3)
    )
    adcs = ADCSSubsystem(
        magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 1.0) for axis in np.eye(3)],
        sensors=[cast(Sensor, magnetometer)],
        N=2,
        state_machine=ADCSStateMachine(initial=mode.name, modes=[mode]),
    )
    radius = 7_000_000.0
    speed = np.sqrt(3.986004418e14 / radius)
    state = State(
        AttitudeState(q0, rate),
        OrbitalState.from_cartesian(
            (0.0, -radius / np.sqrt(2.0), radius / np.sqrt(2.0)), (speed, 0.0, 0.0), EPOCH
        ),
    )
    return simulate(
        Satellite(SatelliteGeometry(mass=4.0, inertia=inertia, panels=[]), adcs),
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=tf, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal" if isinstance(mode.goal, QuaternionGoal) else "estimated",
            angular_rate="ideal",
        ),
        resultsformat=ResultsFormat(N=100, satellite_attitude=True, satellite_rate=True),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_closed_loop_stops_a_tumble(backend: str) -> None:
    """0.2.2's ``stop_rot_moving`` case: its satellite, gains and pass mark.

    Inertia diag(3.4, 2.9, 1.3) kg m^2, ``lambda_s = 0.003``, ``lambda_q = 0.002``,
    no goal, a start rate near 1 deg/s; 0.2.2 required the final rate below
    2e-3 rad/s. With no goal the attitude error is zero and the rate error is the rate.
    """
    rng = np.random.default_rng(37)
    axis = rng.normal(size=3)
    q0 = rng.normal(size=4)
    rate = axis / np.linalg.norm(axis) * np.radians(rng.uniform(0.75, 1.2))
    mode = ADCSMode("stop", controller=Wisniewski(lambda_s=0.003, lambda_q=0.002))
    sat = _closed_loop(
        backend, np.diag((3.4, 2.9, 1.3)), q0 / np.linalg.norm(q0), rate, mode, 3000.0
    )
    speed = np.linalg.norm(np.asarray(sat.satellite_rate, dtype=np.float64), axis=1)
    assert speed[0] > 0.01
    assert speed[-1] < 2e-3
    assert speed[-1] < 0.05 * speed[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_closed_loop_pointing_converges(backend: str) -> None:
    """From 29 degrees off a fixed inertial attitude, pointing settles within two hours."""
    q0 = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
    mode = ADCSMode(
        "pointing",
        goal=QuaternionGoal(IDENTITY),
        controller=Wisniewski(lambda_s=0.003, lambda_q=0.0002),
    )
    sat = _closed_loop(
        backend, np.diag((0.15, 0.12, 0.08)), q0, np.array([5e-4, -5e-4, 5e-4]), mode, 7200.0
    )
    angle = 2.0 * np.degrees(np.arccos(np.clip(np.abs(sat.satellite_attitude[:, 0]), 0.0, 1.0)))
    assert abs(angle[0] - 28.6) < 0.1
    assert angle[-1] < 2.0


def test_python_class_is_the_022_law() -> None:
    """The exported names: Wisniewski is the sliding-mode law, WisniewskiPD the PD law."""
    assert Wisniewski(0.01, 0.02).kind != WisniewskiPD(0.01, 0.02).kind
    assert {"lambda_s", "lambda_q", "gyro_compensation"} <= set(Wisniewski.__dataclass_fields__)
