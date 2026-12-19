"""Every controller kind through simulate() on Python, C++ and Rust.

Python is the reference. Each scenario is a short closed loop with sensors of
negligible noise (the noisy case is in ``test_sensor_noise_parity.py``) so the
backends receive the same readings and the comparison isolates the conversion
layer: how simulate() hands a controller, goal, allocator and desaturation law
to each backend and how each backend runs the loop on the coupled RK4, coupled
DOP853 and split solvers.

Besides the three-way comparison, the B-dot command is checked against its
closed form on every backend: ``m_k = -k (B_k - B_{k-1}) / dt_ctrl`` on that
backend's own recorded readings, ``m_0 = 0``, and no kinetic energy gain.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    Magnetorquer,
    OnboardInputs,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BCross,
    BDot,
    HoganSchaubManagement,
    L2Allocator,
    LInfinityAllocator,
    Lovera,
    MagSpin,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
    QuaternionPD,
    Wisniewski,
    WisniewskiPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    LPAllocator,
    QPAllocator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    QuaternionGoal,
    VectorGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

from ._harness import (
    COMMAND_ATOL,
    IDENTITY,
    NATIVE,
    SOLVERS,
    STATE_TOL,
    Case,
    assert_fields_match,
    environment,
    fmt,
    initial_state,
    make_solver,
    no_disturbances,
    run_case,
)

DT = 0.5
EVERY = 2  # control period in solver steps
TF = 20.0
INERTIA = np.diag((0.08, 0.06, 0.03))
GOAL_Q = np.array([math.cos(0.1), 0.0, math.sin(0.1), 0.0])
TINY = 1e-30  # sensor noise variance small enough that the readings are the truth to 1e-15


def _sensors() -> list:
    return [
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, TINY * np.eye(3), np.zeros(3)),
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, TINY * np.eye(3), np.zeros(3)),
    ]


def _magnetorquers(max_dipole: float = 0.3) -> list:
    return [Magnetorquer((0.0, 0.0, 0.0), tuple(a), max_dipole) for a in np.eye(3)]


MAGNETIC = {
    "bdot": (lambda: BDot(gain=3.0e4), None),
    "bcross": (lambda: BCross(gain=2.0e-4), None),
    "lovera": (
        lambda: Lovera(kp=np.diag((2e-5, 3e-5, 4e-5)), kd=np.diag((4e-4, 5e-4, 6e-4)), epsilon=0.7),
        lambda: QuaternionGoal(tuple(GOAL_Q)),
    ),
    "wisniewski": (
        lambda: Wisniewski(
            lambda_s=np.diag((0.010, 0.012, 0.015)),
            lambda_q=np.diag((2e-3, 3e-3, 4e-3)),
            gyro_compensation=True,
        ),
        lambda: QuaternionGoal(tuple(GOAL_Q)),
    ),
    "wisniewski_pd": (
        lambda: WisniewskiPD(kp=np.diag((0.2, 0.3, 0.4)), kd=np.diag((4.0, 5.0, 6.0))),
        lambda: QuaternionGoal(tuple(GOAL_Q)),
    ),
    "magspin": (
        lambda: MagSpin(axis=(0.0, 0.0, 1.0), target_momentum=7e-4, k=2e4),
        lambda: VectorGoal(inertial_vector=(0.0, 0.8, 0.6), body_axis=(0.0, 0.0, 1.0)),
    ),
}
# A controller handed to ADCSSubsystem(controller=...) runs with no goal, so
# only the laws that need none can be placed there.
GOALLESS = ("bdot", "bcross")
MAG_FIELDS = ("satellite_attitude", "satellite_rate", "magnetometer_reading", "gyroscope_reading",
              "commanded_magnetic_dipole")


def _magnetic_case(law: str, placement: str, solver: str) -> Case:
    make_controller, make_goal = MAGNETIC[law]
    if placement == "mode":
        goal = make_goal() if make_goal else QuaternionGoal(tuple(GOAL_Q))
        adcs = ADCSSubsystem(
            magnetorquers=_magnetorquers(),
            sensors=_sensors(),
            N=EVERY,
            state_machine=ADCSStateMachine(
                initial="control",
                modes=[ADCSMode(name="control", goal=goal, controller=make_controller())],
            ),
        )
    else:
        adcs = ADCSSubsystem(
            magnetorquers=_magnetorquers(), sensors=_sensors(), N=EVERY, controller=make_controller()
        )
    spin = (0.0, 0.0, 7e-4 / 0.03) if law == "magspin" else (0.05, -0.04, 0.03)
    return Case(
        satellite=Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs),
        environment=environment(),
        dynamics=no_disturbances(),
        state=initial_state(rates=spin, attitude=np.array([math.cos(0.25), 0.15, 0.0, 0.2]) / np.linalg.norm([math.cos(0.25), 0.15, 0.0, 0.2])),
        solver=make_solver(solver, DT, TF),
        resultsformat=fmt(N=EVERY, **{name: True for name in MAG_FIELDS}),
        onboard_inputs=None
        if law in GOALLESS
        else OnboardInputs(attitude="ideal", angular_rate="ideal"),
    )


def _magnetic_run(law: str, placement: str, solver: str, backend: str) -> dict[str, np.ndarray]:
    return run_case(f"mag-{law}-{placement}-{solver}", lambda: _magnetic_case(law, placement, solver), backend)


MAG_PARAMS = [
    (law, placement, solver)
    for law in MAGNETIC
    for placement in ("mode", "controller")
    for solver in SOLVERS
    if placement == "mode" or law in GOALLESS
]


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize(("law", "placement", "solver"), MAG_PARAMS, ids=["-".join(p) for p in MAG_PARAMS])
def test_magnetic_controller_matches_python(law: str, placement: str, solver: str, backend: str) -> None:
    ref = _magnetic_run(law, placement, solver, "Python")
    act = _magnetic_run(law, placement, solver, backend)
    rtol, atol = STATE_TOL[solver]
    spec = {name: (rtol, atol) for name in ("satellite_attitude", "satellite_rate", "magnetometer_reading", "gyroscope_reading")}
    spec["commanded_magnetic_dipole"] = (0.0, COMMAND_ATOL if solver != "dop853" else 1e-8)
    assert_fields_match(ref, act, spec, label=f"{backend} {law} {placement} {solver}")


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("placement", ("mode", "controller"))
def test_bdot_closed_form(placement: str, solver: str, backend: str) -> None:
    """m_k = -k (B_k - B_{k-1}) / dt_ctrl on the backend's own readings, m_0 = 0, energy falls."""
    run = _magnetic_run("bdot", placement, solver, backend)
    dipole = run["commanded_magnetic_dipole"]
    field = run["magnetometer_reading"].reshape(len(dipole), -1)[:, :3]
    expected = -3.0e4 * np.diff(field, axis=0) / (EVERY * DT)
    np.testing.assert_array_equal(dipole[0], np.zeros(3))
    # The saturation at 0.3 A m^2 per axis clips the largest commands.
    np.testing.assert_allclose(dipole[1:], np.clip(expected, -0.3, 0.3), rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(dipole)) > 1e-2
    rate = run["satellite_rate"]
    energy = 0.5 * np.einsum("ij,jk,ik->i", rate, INERTIA, rate)
    assert energy[-1] < energy[0], "B-dot removed no kinetic energy"
    # The sampled law only approximates dT/dt <= 0 (the field also changes along
    # the orbit), so allow a rise of at most 0.1 % of the initial energy per row.
    assert np.max(np.diff(energy)) < 1e-3 * energy[0]


# ---------------------------------------------------------------- AttitudeController

def _pyramid() -> list:
    beta = math.radians(54.735610317245346)
    s, c = math.sin(beta), math.cos(beta)
    axes = [(s, 0.0, c), (0.0, s, c), (-s, 0.0, c), (0.0, -s, c)]
    return [ReactionWheel((0.0, 0.0, 0.0), ax, 1e-4, 0.02, 0.5) for ax in axes]


FEEDBACK = {
    "mrp": lambda: MRPFeedbackLinearized(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
    "quatpd": lambda: QuaternionPD(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
}
ALLOCATOR = {"l2": L2Allocator, "linf": LInfinityAllocator, "lp": LPAllocator, "qp": QPAllocator}
DESAT = {
    "none": NoDesaturation,
    "hogan": lambda: HoganSchaubManagement(gain=2e-3, target_momentum=0.0, mtq_gain=5e3),
}
ATT_FIELDS = ("satellite_attitude", "satellite_rate", "satellite_wheel_momenta", "reference_torque",
              "commanded_wheel_torque", "commanded_magnetic_dipole", "goal_attitude")


def _attitude_case(feedback: str, allocator: str, desat: str, solver: str, placement: str) -> Case:
    controller = AttitudeController(
        feedback=FEEDBACK[feedback](),
        feedforward=Passthrough(),
        allocator=ALLOCATOR[allocator](),
        desaturation=DESAT[desat](),
    )
    goal = QuaternionGoal(tuple(GOAL_Q))
    wheels = _pyramid()
    kwargs = {
        "reaction_wheels": wheels,
        "magnetorquers": _magnetorquers(0.5),
        "sensors": _sensors(),
        "N": EVERY,
    }
    if placement == "mode":
        adcs = ADCSSubsystem(
            state_machine=ADCSStateMachine(
                initial="hold", modes=[ADCSMode(name="hold", goal=goal, controller=controller)]
            ),
            **kwargs,
        )
    else:
        adcs = ADCSSubsystem(controller=controller, **kwargs)
    return Case(
        satellite=Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs),
        environment=environment(),
        dynamics=no_disturbances(),
        state=initial_state(rates=(0.02, -0.01, 0.015), wheel_count=len(wheels)),
        solver=make_solver(solver, DT, TF),
        resultsformat=fmt(N=EVERY, **{name: True for name in ATT_FIELDS}),
        onboard_inputs=OnboardInputs(
            attitude="ideal" if placement == "mode" else "estimated",
            angular_rate="ideal",
            wheel_momentum="ideal",
        ),
    )


def _attitude_run(params: tuple[str, ...], backend: str) -> dict[str, np.ndarray]:
    return run_case("att-" + "-".join(params), lambda: _attitude_case(*params), backend)


# The full feedback x allocator x desaturation product on coupled RK4 with the
# controller in a mode; the other solvers and the mode-less placement run the
# default allocator pair with and without desaturation.
ATT_PARAMS = [
    (fb, al, ds, "rk4", "mode") for fb in FEEDBACK for al in ALLOCATOR for ds in DESAT
] + [
    (fb, "l2", ds, solver, placement)
    for fb in FEEDBACK
    for ds in DESAT
    for solver, placement in (("dop853", "mode"), ("split", "mode"), ("rk4", "controller"))
]


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("params", ATT_PARAMS, ids=["-".join(p) for p in ATT_PARAMS])
def test_attitude_controller_matches_python(params: tuple[str, ...], backend: str) -> None:
    solver = params[3]
    ref = _attitude_run(params, "Python")
    act = _attitude_run(params, backend)
    rtol, atol = STATE_TOL[solver]
    spec = {
        name: (rtol, atol)
        for name in ("satellite_attitude", "satellite_rate", "satellite_wheel_momenta", "goal_attitude")
    }
    command_atol = COMMAND_ATOL if solver != "dop853" else 1e-8
    for name in ("reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole"):
        spec[name] = (0.0, command_atol)
    assert_fields_match(ref, act, spec, label=f"{backend} {'-'.join(params)}")


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_attitude_controller_converges_toward_goal(backend: str) -> None:
    """The closed loop must do something: the attitude error to the goal shrinks (any backend)."""
    run = _attitude_run(("mrp", "l2", "none", "rk4", "mode"), backend)
    q = run["satellite_attitude"]
    err = 2.0 * np.arccos(np.clip(np.abs(q @ GOAL_Q), 0.0, 1.0))
    assert err[-1] < 0.5 * err[0]
    assert np.max(np.abs(run["commanded_wheel_torque"])) > 1e-6
