"""Fast parity tests for OBC state machine triggers, boolean combinators, and .puml export."""

from __future__ import annotations

import importlib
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
    IGRF14,
    KeplerianOrbitalPropagator,
    OnboardInputs,
    OrbitalSolver,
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
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import L2Allocator
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.OBC_subsystem import (
    ACEAbove,
    ACEBelow,
    After,
    And,
    Completion,
    CovarianceAbove,
    CovarianceBelow,
    FDIRTriggered,
    InEclipse,
    InFOV,
    Mode,
    Not,
    OBCSubsystem,
    Or,
    RateAbove,
    RateBelow,
    StateMachine,
    Telecommand,
    Transition,
    WheelAbove,
    WheelBelow,
)

OBC_MODULES = {
    "Python": "GenADCS.backends.python.hardware.OBC_subsystem",
    "C": "GenADCS.backends.cpp.hardware.OBC_subsystem",
    "Rust": "GenADCS.backends.rust.hardware.OBC_subsystem",
}


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_boolean_trigger_construction_and_validation(backend: str):
    mod = importlib.import_module(OBC_MODULES[backend])

    rb = mod.RateBelow(0.05)
    ra = mod.RateAbove(0.5)
    ab = mod.ACEBelow(0.1)
    aa = mod.ACEAbove(0.2)
    wa = mod.WheelAbove(0.02)
    wb = mod.WheelBelow(0.005)
    ca = mod.CovarianceAbove(1.0)
    cb = mod.CovarianceBelow(0.01)
    ecl = mod.InEclipse()
    sunlit = ~ecl

    assert ecl.negate is False
    assert sunlit.negate is True

    expr = (rb & sunlit) | (wa & ~ab) | mod.And([ra, aa]) | mod.Or([wb, ca, cb])
    assert expr is not None
    assert isinstance(mod.Not(mod.After(5.0)), mod.Not)

    # Disallowed triggers inside boolean operators
    for bad in (mod.Telecommand("GO"), mod.Completion(), mod.FDIRTriggered()):
        with pytest.raises((TypeError, ValueError)):
            _ = bad & rb
        with pytest.raises((TypeError, ValueError)):
            _ = rb | bad
        with pytest.raises((TypeError, ValueError)):
            _ = ~bad

    # Invalid thresholds
    for cls in (
        mod.RateBelow,
        mod.RateAbove,
        mod.ACEBelow,
        mod.ACEAbove,
        mod.WheelAbove,
        mod.WheelBelow,
        mod.CovarianceAbove,
        mod.CovarianceBelow,
    ):
        with pytest.raises(ValueError):
            cls(-0.1)
        with pytest.raises(ValueError):
            cls(float("nan"))


def test_puml_export_parity_across_backends(tmp_path):
    pumls = {}
    for backend, mod_path in OBC_MODULES.items():
        mod = importlib.import_module(mod_path)
        in_fov = mod.InFOV(lat=78.2, lon=15.4, max_off_nadir_deg=60.0)
        sm = mod.StateMachine(
            initial="boot",
            modes=[
                mod.Mode("boot"),
                mod.Mode(
                    "nominal",
                    initial_submode="sun",
                    submodes=[mod.Mode("sun"), mod.Mode("downlink")],
                ),
                mod.Mode("safe"),
            ],
            transitions=[
                mod.Transition("boot", "nominal", mod.RateBelow(0.02) & ~mod.InEclipse()),
                mod.Transition("nominal.sun", "nominal.downlink", in_fov & mod.ACEBelow(0.05)),
                mod.Transition("nominal.downlink", "nominal.sun", ~in_fov | mod.InEclipse()),
                mod.Transition("nominal.*", "safe", mod.WheelAbove(0.5) | mod.CovarianceAbove(1.0)),
            ],
        )
        obc = mod.OBCSubsystem(state_machine=sm)
        puml_sm = sm.to_puml(title="Parity Test")
        puml_obc = obc.to_puml(title="Parity Test")
        assert puml_sm == puml_obc
        assert "@startuml" in puml_obc and "@enduml" in puml_obc
        assert "RateBelow(0.02)" in puml_obc
        assert "~InEclipse" in puml_obc
        assert "WheelAbove(0.5)" in puml_obc
        assert "CovarianceAbove(1)" in puml_obc or "CovarianceAbove(1.0)" in puml_obc

        out_file = tmp_path / f"{backend}.puml"
        obc.export_puml(out_file, title="Parity Test")
        assert out_file.read_text(encoding="utf-8") == puml_obc
        pumls[backend] = puml_obc

    assert pumls["Python"] == pumls["C"] == pumls["Rust"]


def _make_base_sat(obc: OBCSubsystem, *, with_estimator: bool = False) -> Satellite:
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    rws = [ReactionWheel((0.0, 0.0, 0.0), ax, 1e-3, 0.01, 0.5) for ax in axes]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )

    sensors = []
    estimator = None
    if with_estimator:
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        sensors = [
            Gyroscope(
                position=np.zeros(3),
                orientation=identity,
                misalignment=identity,
                saturation_value=10.0,
                noise=(1e-4) ** 2 * np.eye(3),
                bias=np.zeros(3),
            ),
        ]
        estimator = AttitudeMEKF(
            identity, np.zeros(3), 1e-4 * np.eye(6), 1e-8 * np.eye(3)
        )

    adcs = ADCSSubsystem(
        sensors=sensors,
        reaction_wheels=rws,
        estimator=estimator,
        state_machine=ADCSStateMachine(
            initial="hold",
            modes=[
                ADCSMode(
                    "hold",
                    goal=QuaternionGoal(np.array([1.0, 0.0, 0.0, 0.0])),
                    controller=ctrl,
                ),
            ],
        ),
    )
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def test_rate_wheel_and_eclipse_parity_across_backends():
    jd = 2_461_000.5
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    sun_km = env.ephemeris.position(0, jd)
    sun_dir = sun_km / np.linalg.norm(sun_km)

    # Spacecraft on the sunlit side vs nightside (umbra)
    pos_sunlit = tuple((6_878_137.0 * sun_dir).tolist())
    pos_eclipse = tuple((-6_878_137.0 * sun_dir).tolist())
    # Perpendicular orbital velocity
    perp = np.cross(sun_dir, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(perp) < 1e-3:
        perp = np.cross(sun_dir, np.array([0.0, 1.0, 0.0]))
    perp = perp / np.linalg.norm(perp)
    vel = tuple((7_600.0 * perp).tolist())

    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="init",
            modes=[Mode("init"), Mode("sun_low_rate"), Mode("ecl_or_wheel"), Mode("high_rate")],
            transitions=[
                Transition("init", "high_rate", RateAbove(0.08), priority=10),
                Transition("init", "sun_low_rate", RateBelow(0.05) & ~InEclipse(), priority=5),
                Transition("init", "ecl_or_wheel", InEclipse() | WheelAbove(0.1), priority=1),
                Transition("sun_low_rate", "ecl_or_wheel", WheelBelow(0.05) & InEclipse()),
            ],
        )
    )
    sat = _make_base_sat(obc)
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=0.5)),
        tf=2.0,
    )
    rf = ResultsFormat(N=1, obc_mode=True)

    # Case 1: sunlit + low rate -> sun_low_rate (1)
    s1 = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(position=pos_sunlit, velocity=vel, julian_date=jd),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    # Case 2: eclipse + low rate -> ecl_or_wheel (2)
    s2 = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(position=pos_eclipse, velocity=vel, julian_date=jd),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    # Case 3: high rate -> high_rate (3)
    s3 = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.12, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(position=pos_sunlit, velocity=vel, julian_date=jd),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    # Case 4: sunlit + wheel above 0.1 + rate 0.06 (not < 0.05) -> ecl_or_wheel (2)
    s4 = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.06, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(position=pos_sunlit, velocity=vel, julian_date=jd),
        internal=WheelMomentumState(wheel_momentum=np.array([0.0, 0.0, 0.2])),
    )

    for state, expected_mode in [(s1, 1), (s2, 2), (s3, 3), (s4, 2)]:
        modes = {}
        for backend in ("Python", "C", "Rust"):
            res = simulate(
                sat,
                env,
                DynamicsConfig(forces=[], torques=[]),
                state,
                solver,
                backend=backend,
                resultsformat=rf,
                onboard_inputs=OnboardInputs(
                    attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
                ),
            )
            modes[backend] = int(res.satellites["sat_000"].obc_mode.ravel()[-1])
        assert modes["Python"] == expected_mode
        assert modes["C"] == expected_mode
        assert modes["Rust"] == expected_mode


def test_ace_and_covariance_parity_across_backends():
    jd = 2_461_000.5
    env = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="acquire",
            modes=[
                Mode("acquire", bindings={"adcs": "hold"}),
                Mode("fine", bindings={"adcs": "hold"}),
                Mode("large_err", bindings={"adcs": "hold"}),
            ],
            transitions=[
                Transition("acquire", "large_err", ACEAbove(0.5) | CovarianceAbove(0.5), priority=10),
                Transition("acquire", "fine", ACEBelow(0.1) & CovarianceBelow(0.05), priority=5),
            ],
        )
    )
    sat_est = _make_base_sat(obc, with_estimator=True)
    sat_no_est = _make_base_sat(obc, with_estimator=False)
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=0.5)),
        tf=2.0,
    )
    rf = ResultsFormat(N=1, obc_mode=True)

    # Small attitude error from [1, 0, 0, 0] and small initial covariance -> fine (1)
    s_fine = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_600.0, 0.0), julian_date=jd
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    # 90 deg rotation (~1.57 rad > 0.5 rad) without estimator -> large_err (2)
    s_err = State(
        attitude=AttitudeState(
            orientation=(np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0),
            rates=(0.0, 0.0, 0.0),
        ),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 7_600.0, 0.0), julian_date=jd
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )

    for sat, state, expected_mode in [(sat_est, s_fine, 1), (sat_no_est, s_err, 2)]:
        modes = {}
        for backend in ("Python", "C", "Rust"):
            res = simulate(
                sat,
                env,
                DynamicsConfig(forces=[], torques=[]),
                state,
                solver,
                backend=backend,
                resultsformat=rf,
                onboard_inputs=OnboardInputs(wheel_momentum="ideal")
                if sat is sat_est
                else OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"),
            )
            modes[backend] = int(res.satellites["sat_000"].obc_mode.ravel()[-1])
        assert modes["Python"] == expected_mode
        assert modes["C"] == expected_mode
        assert modes["Rust"] == expected_mode
