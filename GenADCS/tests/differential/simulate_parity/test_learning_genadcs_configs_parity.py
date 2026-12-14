"""The Learning GenADCS example configurations, shortened, on every backend.

``GenADCS/examples/learning_genadcs`` is documented as tested on all three
backends. ``GenADCS/tests/examples/test_lesson_scripts.py`` runs the scripts
themselves, but it is slow (minutes) and its CI job is disabled, and the
scripts hard-code their end times (one orbit, or three), so they cannot be run
short from here. This module builds the same configurations (same hardware,
controllers, state machines, solvers and noise) with end times of a minute and
compares the headline numbers the examples print, so the conversion paths the
examples exercise are covered by the regular differential run.

* quickstart.py: zonal J2 force, coupled RK4.
* solvers.py: one torque-free tumble on the three solver paths.
* build_satellite.py: B-dot on a 3U with realistic sensor noise and an MEKF,
  on the split solver, with gravity gradient.
* state_machines.py: the OBC and ADCS state machines with a checkout timer, a
  telecommand, rate and eclipse triggers, a ground-station field of view, a
  wheel trigger and FDIR, with the example's times divided by 60.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    Magnetorquer,
    OrbitalState,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    WheelMomentumState,
)
from GenADCS.backends.python.dynamics import StaticGravityGradientModel, ZonalForceModel
from GenADCS.backends.python.hardware import (
    FDIR,
    ADCSMode,
    ADCSStateMachine,
    After,
    AngularRateMonitor,
    AttitudeController,
    BDot,
    InEclipse,
    InFOV,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    RateBelow,
    Telecommand,
    Transition,
    WheelAbove,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal, NoGoal, SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

from ._harness import (
    IDENTITY,
    NATIVE,
    STATE_TOL,
    Case,
    assert_fields_match,
    fmt,
    make_solver,
    run_case,
)


def _tumble_state(**kwargs) -> State:
    return State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_612.6, 0.0), julian_date=2_461_000.5
        ),
        **kwargs,
    )


def _quickstart() -> Case:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    environment = Environment(planetary_body=Earth())
    return Case(
        Satellite(geometry=geometry),
        environment,
        DynamicsConfig(forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]),
        _tumble_state(),
        make_solver("rk4", 0.25, 60.0),
        fmt(satellite_attitude=True, satellite_rate=True, satellite_position=True, satellite_velocity=True),
    )


def _solvers(solver: str) -> Case:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    return Case(
        Satellite(geometry=geometry),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        _tumble_state(),
        make_solver(solver, 0.5, 60.0),
        fmt(satellite_attitude=True, satellite_rate=True, satellite_position=True, satellite_velocity=True),
    )


def _build_satellite() -> Case:
    half_pi = np.pi / 2
    faces = (
        ((0.05, 0.0, 0.0), (0.0, half_pi, 0.0), (0.1, 0.3)),
        ((-0.05, 0.0, 0.0), (0.0, -half_pi, 0.0), (0.1, 0.3)),
        ((0.0, 0.05, 0.0), (-half_pi, 0.0, 0.0), (0.1, 0.3)),
        ((0.0, -0.05, 0.0), (half_pi, 0.0, 0.0), (0.1, 0.3)),
        ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1)),
        ((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1)),
    )
    geometry = SatelliteGeometry(
        mass=4.0,
        inertia=np.diag((0.035, 0.035, 0.008)),
        panels=[SatellitePanel(position=p, orientation=o, dimensions=d) for p, o, d in faces],
    )
    magnetorquers = [Magnetorquer((0.0, 0.0, 0.0), a, 0.2) for a in ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))]
    magnetometer = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, (5e-8) ** 2 * np.eye(3), np.zeros(3))
    gyroscope = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, (1e-4) ** 2 * np.eye(3), np.zeros(3))
    mekf = AttitudeMEKF(IDENTITY, np.zeros(3), 1e-2 * np.eye(6), 1e-8 * np.eye(3))
    adcs = ADCSSubsystem(
        magnetorquers=magnetorquers, sensors=[magnetometer, gyroscope], estimator=mekf,
        controller=BDot(gain=2e4), N=4,
    )
    return Case(
        Satellite(geometry=geometry, adcs=adcs),
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[StaticGravityGradientModel(geometry)]),
        State(
            attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.08, -0.06, 0.05)),
            orbit=OrbitalState.from_cartesian(
                position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 5_382.9, 5_382.9), julian_date=2_461_000.5
            ),
        ),
        make_solver("split", 0.25, 120.0),
        fmt(N=4, satellite_rate=True, estimated_rate=True, estimated_attitude=True,
            commanded_magnetic_dipole=True),
        seed=0,
    )


def _state_machines(conflict: bool = True) -> Case:
    """state_machines.py with its times divided by 60 (checkout 5 s, telecommand at 40 s).

    The example's ``detumble`` ADCS mode switches the magnetorquers on while the
    OBC ``checkout`` mode, which binds it, switches every actuator off. On the
    split solver Python lets the OBC binding win and the compiled backends let the
    ADCS mode win (see test_state_machines_parity.py); with
    ``conflict=False`` the ADCS modes leave the magnetorquers alone so that the
    rest of the configuration can be compared.
    """
    on = {"reaction_wheels": False, "magnetorquers": True} if conflict else {"reaction_wheels": False}
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    wheels = [ReactionWheel((0.0, 0.0, 0.0), a, 1e-3, 0.01, 0.05) for a in axes]
    magnetorquers = [Magnetorquer((0.0, 0.0, 0.0), a, 0.5) for a in axes]
    magnetometer = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-16 * np.eye(3), np.zeros(3))
    pointing = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4), feedforward=Passthrough(), allocator=L2Allocator()
    )
    ground_station = CoordinateGoal(lat=78.2, lon=15.4)
    adcs = ADCSSubsystem(
        reaction_wheels=wheels, magnetorquers=magnetorquers, sensors=[magnetometer],
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e4),
                         actuators=on),
                ADCSMode("sun_point", goal=SunGoal(), controller=pointing, actuators={"*": True}),
                ADCSMode("downlink", goal=ground_station, controller=pointing),
                ADCSMode("safe", goal=NoGoal(), controller=BDot(gain=5e4), actuators=on),
            ],
        ),
    )
    in_view = InFOV(lat=78.2, lon=15.4, max_off_nadir_deg=60.0)
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="checkout",
            modes=[
                Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}}),
                Mode("detumble", bindings={"adcs": "detumble"}),
                Mode("nominal", initial_submode="sun_point", submodes=[
                    Mode("sun_point", bindings={"adcs": "sun_point"}),
                    Mode("downlink", bindings={"adcs": "downlink"}),
                ]),
                Mode("safe_mode", bindings={"adcs": "safe"}),
            ],
            transitions=[
                Transition("checkout", "detumble", After(5.0)),
                Transition("detumble", "nominal", Telecommand("ENTER_NOMINAL")),
                Transition("detumble", "nominal", RateBelow(0.015) & ~InEclipse()),
                Transition("nominal.sun_point", "nominal.downlink", in_view & ~InEclipse()),
                Transition("nominal.downlink", "nominal.sun_point", ~in_view | InEclipse()),
                Transition("nominal.*", "detumble", WheelAbove(0.5)),
                Transition("*", "safe_mode", Telecommand("ENTER_SAFE")),
            ],
        ),
        fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.5)], safe_mode="safe_mode"),
        timeline=[(40.0, "ENTER_NOMINAL")],
    )
    return Case(
        Satellite(geometry=geometry, adcs=adcs, obc=obc),
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.05, -0.04, 0.03)),
            orbit=OrbitalState.from_cartesian(
                position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 1_329.0, 7_496.0), julian_date=2_461_000.5
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        make_solver("split", 0.5, 80.0),
        fmt(N=2, obc_mode=True, adcs_mode=True, satellite_rate=True, satellite_attitude=True,
            commanded_wheel_torque=True, commanded_magnetic_dipole=True),
    )


EXAMPLES = {
    "quickstart": (_quickstart, "rk4"),
    "solvers-rk4": (lambda: _solvers("rk4"), "rk4"),
    "solvers-dop853": (lambda: _solvers("dop853"), "dop853"),
    "solvers-split": (lambda: _solvers("split"), "split"),
    "build_satellite": (_build_satellite, "split"),
    "state_machines": (_state_machines, "split"),
    "state_machines-no-conflict": (lambda: _state_machines(conflict=False), "split"),
}
XFAIL_ACTUATOR_PRECEDENCE = pytest.mark.xfail(
    strict=True,
    reason="Python's split solver keeps the magnetorquers off in checkout (the OBC binding wins over the ADCS "
    "mode mask), so B-dot never acts; C++, Rust and Python's coupled solvers give them to the ADCS mode "
    "(dipole 0.07 A m^2, rate off by 5e-4 rad/s at 47 s)",
)


def _run(name: str, backend: str) -> dict[str, np.ndarray]:
    build, _ = EXAMPLES[name]
    return run_case(f"example-{name}", build, backend)


CASES = [
    pytest.param(name, backend, marks=[XFAIL_ACTUATOR_PRECEDENCE] if name == "state_machines" else [])
    for name in EXAMPLES
    for backend in NATIVE
]


@pytest.mark.parametrize(("name", "backend"), CASES)
def test_example_configuration_matches_python(name: str, backend: str) -> None:
    ref = _run(name, "Python")
    act = _run(name, backend)
    solver = EXAMPLES[name][1]
    rtol, atol = STATE_TOL[solver]
    spec = {k: (rtol, atol) for k in ("satellite_attitude", "satellite_rate", "satellite_position",
                                      "satellite_velocity") if k in ref}
    exact: tuple[str, ...] = ()
    if name.startswith("state_machines"):
        exact = ("obc_mode", "adcs_mode")
        spec["commanded_wheel_torque"] = (0.0, 1e-10)
        spec["commanded_magnetic_dipole"] = (0.0, 1e-10)
    if name == "build_satellite":
        spec["commanded_magnetic_dipole"] = (0.0, 1e-10)
        # Measured 8e-9 rad (C++ 5e-9) from the first update on: the Python MEKF
        # and the compiled ones differ in operation order, not by rounding alone.
        spec["estimated_rate"] = (0.0, 1e-9)
        spec["estimated_attitude"] = (0.0, 5e-8)
    assert_fields_match(ref, act, spec, exact=exact, label=f"{backend} {name}")


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_build_satellite_detumbles(backend: str) -> None:
    """The example's headline: B-dot lowers the body rate (the printed 'rate -> rate' pair)."""
    run = _run("build_satellite", backend)
    rates = np.linalg.norm(run["satellite_rate"], axis=1)
    assert rates[-1] < 0.98 * rates[0]
    assert np.all(np.isfinite(run["estimated_rate"]))


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_state_machines_visit_the_expected_modes(backend: str) -> None:
    """checkout -> detumble -> nominal (by the telecommand) on every backend."""
    run = _run("state_machines-no-conflict", backend)
    obc = run["obc_mode"].reshape(len(run["times_s"]), -1)[:, 0].astype(int)
    assert list(dict.fromkeys(obc.tolist()))[:3] == [0, 1, 2]


@pytest.mark.parametrize("backend", ("Python", *NATIVE))
def test_solvers_example_paths_agree_on_one_backend(backend: str) -> None:
    """The example's own cross-check: torque-free, two-body, so all three solvers end together."""
    final = {}
    for name in ("solvers-rk4", "solvers-dop853", "solvers-split"):
        final[name] = _run(name, backend)["satellite_attitude"][-1]
    ref = final["solvers-rk4"]
    for name, q in final.items():
        assert min(np.linalg.norm(q - ref), np.linalg.norm(q + ref)) < 1e-6, name
