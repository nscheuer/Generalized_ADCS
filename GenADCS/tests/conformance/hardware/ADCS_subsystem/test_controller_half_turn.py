"""A quaternion and its negative must yield the same command even at 180 degrees."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
INERTIA = 0.125 * np.eye(3)
KP = 0.02 * np.eye(3)
BACKENDS = ("Python", "C", "Rust")


def _torques(
    adcs_api: ModuleType, q: np.ndarray, goal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    feedback = import_module(f"{adcs_api.__name__}.controllers.feedback")
    axes = np.empty((0, 3))
    mrp = feedback.mrp_feedback_linearized_step(
        q, ZERO, goal, ZERO, ZERO, ZERO, np.empty(0), INERTIA, INERTIA, axes, KP, KP
    )
    pd = feedback.quaternion_pd_step(q, ZERO, goal, ZERO, ZERO, np.empty(0), INERTIA, axes, KP, KP)
    return mrp, pd


@pytest.mark.parametrize("axis", [(1, 0, 0), (-1, 2, -2), (1, -1, -1), (-2, 1, 3)])
def test_exact_half_turn_canonical_torque(adcs_api: ModuleType, axis: tuple[int, int, int]) -> None:
    # Each listed axis has its largest absolute component positive (first on ties).
    unit = np.array(axis) / np.linalg.norm(axis)
    for sign in (-1, 1):
        for scalar in (0.0, -0.0):
            q = np.array([scalar, *(sign * unit)])
            # For current MRP -unit and zero goal the inverse kinematic
            # matrix scales the axial feedback by 1/2. At identity it is I.
            current, pd = _torques(adcs_api, q, IDENTITY)
            goal, pd_goal = _torques(adcs_api, IDENTITY, q)
            np.testing.assert_allclose(current, 2 * INERTIA @ KP @ unit, atol=1e-16)
            np.testing.assert_allclose(goal, -4 * INERTIA @ KP @ unit, atol=1e-16)
            # The PD error is a relative quaternion. Its axis is canonical
            # even when the current and goal rotations are interchanged.
            np.testing.assert_allclose(pd, -KP @ unit, atol=1e-16)
            np.testing.assert_allclose(pd_goal, -KP @ unit, atol=1e-16)


def test_half_turn_from_a_rotated_attitude(adcs_api: ModuleType) -> None:
    # Left-multiplication by a unit pure quaternion only permutes and
    # negates entries. The inputs are exactly orthogonal in real arithmetic.
    for current in (np.array([0.6, 0.8, 0.0, 0.0]), np.array([1.0, 2.0, 3.0, 5.0]) / np.sqrt(39)):
        w, x, y, z = current
        goals = ((-x, w, -z, y), (-y, z, w, -x), (-z, -y, x, w))
        for axis, goal in zip(np.eye(3), goals, strict=True):
            for sign in (-1, 1):
                _, pd = _torques(adcs_api, current, sign * np.array(goal))
                np.testing.assert_allclose(pd, -KP @ axis, atol=1e-16)


@pytest.mark.parametrize("scalar", [-1e-10, 1e-10, -1e-17, 1e-17])
def test_nearby_rotations_keep_their_shorter_turn(adcs_api: ModuleType, scalar: float) -> None:
    # For an axial error of angle a, MRP feedback gives 2 J Kp sin(a/2).
    sine = np.sqrt(1 - scalar**2)
    axis = np.array([np.copysign(sine, scalar), 0.0, 0.0])
    for sign in (-1, 1):
        q = sign * np.array([scalar, sine, 0.0, 0.0])
        mrp, pd = _torques(adcs_api, q, IDENTITY)
        np.testing.assert_allclose(mrp, 2 * INERTIA @ KP @ axis, atol=1e-16)
        np.testing.assert_allclose(pd, KP @ axis, atol=1e-16)


# Every law gives the torque -2e-6 * e at rest. The sliding-mode Wisniewski
# law gives -lambda_s * lambda_q * e there.
LAWS = {
    "Lovera": lambda: g.Lovera(kp=2e-6, kd=1e-3),
    "WisniewskiPD": lambda: g.WisniewskiPD(kp=2e-6, kd=1e-3),
    "Wisniewski": lambda: g.Wisniewski(lambda_s=2e-3, lambda_q=1e-3),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.parametrize(
    ("current", "target"),
    [
        (np.array([0.0, 1.0, 0.0, 0.0]), IDENTITY),
        (np.array([0.6, 0.8, 0.0, 0.0]), np.array([-0.8, 0.6, 0.0, 0.0])),
    ],
)
def test_magnetic_half_turn_uses_the_same_error_as_pd(
    backend: str, law: str, current: np.ndarray, target: np.ndarray
) -> None:
    mode = ADCSMode("point", goal=g.QuaternionGoal(target), controller=LAWS[law]())
    adcs = g.ADCSSubsystem(
        magnetorquers=[g.Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 10.0) for axis in np.eye(3)],
        sensors=[g.Magnetometer(ZERO, IDENTITY, IDENTITY, 1.0, 1e-18 * np.eye(3), ZERO)],
        state_machine=ADCSStateMachine(initial="point", modes=[mode]),
        N=1,
    )
    satellite = g.Satellite(g.SatelliteGeometry(6.0, INERTIA), adcs)
    orbit = g.OrbitalState.from_cartesian((6_900_000, 0, 0), (0, 0, 7600), 2461000.5)
    for sign in (-1, 1):
        out = g.simulate(
            satellite,
            g.Environment(magnetic_field=g.IGRF14()),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(g.AttitudeState(sign * current, ZERO), orbit),
            g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
            backend=backend,
            resultsformat=g.ResultsFormat(
                commanded_magnetic_dipole=True, magnetometer_reading=True
            ),
            onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
        ).satellites["sat_000"]
        field = np.asarray(out.fields["magnetometer_reading"][0], dtype=float).reshape(3)
        torque = np.array([-2e-6, 0.0, 0.0])
        divisor = float(np.linalg.norm(field) if law == "WisniewskiPD" else field @ field)
        expected = np.cross(field, torque) / divisor
        assert np.linalg.norm(expected) > 1e-7
        np.testing.assert_allclose(out.fields["commanded_magnetic_dipole"][0], expected, atol=1e-15)
