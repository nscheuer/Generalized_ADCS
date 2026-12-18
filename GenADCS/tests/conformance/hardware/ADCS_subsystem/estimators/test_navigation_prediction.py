"""The attitude predictor evaluates environmental torques at the selected orbit."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import After, Mode, OBCStateMachine, OBCSubsystem, Transition
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF, OrbitEKF, OrbitGNSS
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
INERTIA = np.diag([0.08, 0.06, 0.05])
POSITION = np.array([7e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 7500.0, 0.0])
OFFSET = np.array([0.0, 3.5e6, 0.0])
DT = 0.05


def _state() -> g.State:
    return g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian(tuple(POSITION), tuple(VELOCITY), 2461000.5),
    )


def _solver(path: str) -> g.Solver | g.CoupledSolver:
    if path == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
            tf=2 * DT,
            progress=False,
        )
    prop = g.CoupledDOP853Propagator(DT) if path == "dop853" else g.CoupledRK4Propagator(DT)
    return g.CoupledSolver(prop, tf=2 * DT, progress=False)


def _gravity_rate(start: np.ndarray, end: np.ndarray, dt: float) -> float:
    # From rest, gravity-gradient torque about Z is 3 mu x y (Iy-Ix) / |r|^5.
    # Over 0.1 s the rotation of the initially aligned axes is below 1e-8 rad.
    def acceleration(r: np.ndarray) -> float:
        factor = 3 * 3.986004415e14 * (INERTIA[1, 1] - INERTIA[0, 0]) / INERTIA[2, 2]
        return float(factor * r[0] * r[1] / np.linalg.norm(r) ** 5)

    return dt * (acceleration(start) + 4 * acceleration((start + end) / 2) + acceleration(end)) / 6


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("source", ["gnss", "ekf", "ideal"])
def test_gravity_gradient_uses_selected_navigation(backend: str, path: str, source: str) -> None:
    receiver = GNSS(1e-10 * np.eye(6), np.r_[OFFSET, np.zeros(3)])
    receiver.enabled = source != "ekf"
    nav = (
        OrbitEKF(POSITION + OFFSET, VELOCITY, np.eye(6), np.zeros((6, 6)))
        if source == "ekf"
        else OrbitGNSS()
    )
    predictor = AttitudeMEKF(
        IDENTITY, np.zeros(3), 1e-12 * np.eye(6), 1e-18, disturbance_torques=("gravity_gradient",)
    )
    adcs = g.ADCSSubsystem(
        sensors=[receiver],
        estimator=predictor,
        orbit_estimator=nav,
        N=2,
    )
    fields = (
        g.simulate(
            g.Satellite(g.SatelliteGeometry(5.0, INERTIA), adcs),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            _state(),
            _solver(path),
            onboard_inputs=g.OnboardInputs(orbit="ideal" if source == "ideal" else "estimated"),
            backend=backend,
            resultsformat=g.ResultsFormat(
                N=2,
                estimated_rate=True,
                estimated_position=True,
                satellite_position=True,
                satellite_rate=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    r = fields["satellite_position" if source == "ideal" else "estimated_position"]
    np.testing.assert_allclose(
        fields["estimated_position"][0], POSITION + OFFSET, rtol=0, atol=1e-3
    )
    expected = _gravity_rate(r[0], r[-1], 2 * DT)
    assert fields["estimated_rate"][-1, 2] == pytest.approx(expected, abs=1e-14)
    np.testing.assert_array_equal(fields["satellite_rate"], 0.0)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_thruster_change_retains_navigation_at_its_time(backend: str) -> None:
    # Zero lever arm isolates the environmental torque. The OBC toggles the
    # thruster halfway between GNSS readings and again at the second reading.
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="wait",
            modes=[
                Mode("wait", bindings={"actuators": {"Thruster": False}}),
                Mode("fire", bindings={"actuators": {"Thruster": True}}),
            ],
            transitions=[
                Transition("wait", "fire", After(DT)),
                Transition("fire", "wait", After(DT)),
            ],
        ),
    )
    adcs = g.ADCSSubsystem(
        N=2,
        sensors=[GNSS(1e-10 * np.eye(6), np.r_[OFFSET, np.zeros(3)])],
        orbit_estimator=OrbitGNSS(),
        estimator=AttitudeMEKF(
            IDENTITY,
            np.zeros(3),
            1e-12 * np.eye(6),
            1e-18,
            disturbance_torques=("gravity_gradient", "thruster"),
        ),
        thrusters=[g.Thruster(position=(0, 0, 0), orientation=(1, 0, 0), thrust=0.01, isp=220.0)],
    )
    fields = (
        g.simulate(
            g.Satellite(g.SatelliteGeometry(5.0, INERTIA), adcs, obc=obc),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            _state(),
            _solver("rk4"),
            backend=backend,
            resultsformat=g.ResultsFormat(
                estimated_rate=True, estimated_position=True, obc_mode=True
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    np.testing.assert_array_equal(fields["obc_mode"][:, 0], [0, 1, 0])
    start, end = fields["estimated_position"][[0, -1]]
    expected = _gravity_rate(start, start, DT) + _gravity_rate(start, end, DT)
    assert fields["estimated_rate"][-1, 2] == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_drag_uses_navigation_velocity(backend: str) -> None:
    # A biased GNSS reports a +Z orbit velocity. With a +Z panel normal,
    # only that velocity projects onto the panel. The true orbit stays in XY.
    speed = 7600.0
    panel = g.SatellitePanel((0.2, 0, 0), (0, 0, 0), (0.3, 0.6), cd=2.2)
    adcs = g.ADCSSubsystem(
        sensors=[GNSS(1e-10 * np.eye(6), np.array([0.0, 0, 0, 0, -7500.0, speed]))],
        orbit_estimator=OrbitGNSS(),
        estimator=AttitudeMEKF(
            IDENTITY, np.zeros(3), 1e-12 * np.eye(6), 1e-18, disturbance_torques=("drag",)
        ),
    )
    density = 1e-10
    dt = 0.001
    fields = (
        g.simulate(
            g.Satellite(g.SatelliteGeometry(5.0, INERTIA, [panel]), adcs),
            g.Environment(
                atmosphere=g.SMADAtmosphere(
                    [500.0, 750.0, 800.0], [density, density, 0.5 * density]
                )
            ),
            g.DynamicsConfig(forces=[], torques=[]),
            _state(),
            g.CoupledSolver(g.CoupledRK4Propagator(dt), tf=dt, progress=False),
            backend=backend,
            resultsformat=g.ResultsFormat(estimated_rate=True, estimated_velocity=True),
        )
        .satellites["sat_000"]
        .fields
    )
    assert fields["estimated_velocity"][0, 2] == pytest.approx(speed)
    # Atmospheric co-rotation lies in XY, so the force component along Z
    # depends only on the GNSS-reported Z velocity squared.
    torque = 0.2 * 0.5 * density * speed**2 * 0.3 * 0.6 * 2.2
    assert fields["estimated_rate"][-1, 1] == pytest.approx(dt * torque / INERTIA[1, 1], rel=5e-5)
