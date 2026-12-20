"""Drawn values of the Euler-angle, MRP and Rodrigues plots for known attitudes.

Results store q_body_from_gcrf, so quaternion_to_dcm(q) is C_body<-GCRF. The
expected values come from elementary rotation matrices and the principal
axis and angle of C_body<-GCRF, not from GenADCS conversion code. The MRP and
Rodrigues plots use the principal-axis convention (sigma = e tan(phi/4),
rho = e tan(phi/2)), which is -MRP(q) and -q_vec/q_w for q = q_body_from_gcrf.

The simulated case is the sign check of docs/attitude_plot_figures.py: a
+0.01 rad/s spin about body z for 17.5 s must draw yaw +0.175 rad
(+10.027 deg), sigma_z +0.04378 and rho_z +0.08772.
"""

from __future__ import annotations

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.shared.plotting import EulerAnglePlot, MRPPlot, RodriguezPlot
from GenADCS.backends.shared.simulationresult.simulationresult import (
    SatelliteResult,
    SimulationResult,
)


def _r1(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, s), (0.0, -s, c)))


def _r2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, 0.0, -s), (0.0, 1.0, 0.0), (s, 0.0, c)))


def _r3(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))


def _hamilton(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pw, pv = p[0], p[1:]
    qw, qv = q[0], q[1:]
    return np.concatenate(([pw * qw - pv @ qv], pw * qv + qw * pv + np.cross(pv, qv)))


def _axis_quaternion(axis: int, angle: float) -> np.ndarray:
    q = np.zeros(4)
    q[0] = math.cos(angle / 2.0)
    q[1 + axis] = math.sin(angle / 2.0)
    return q


def _q_body_from_gcrf_321(roll: float, pitch: float, yaw: float) -> np.ndarray:
    # A frame rotation by +a about axis i is the vector rotation by -a.
    return _hamilton(
        _hamilton(_axis_quaternion(0, -roll), _axis_quaternion(1, -pitch)),
        _axis_quaternion(2, -yaw),
    )


def _principal_axis_angle(c: np.ndarray) -> tuple[np.ndarray, float]:
    angle = math.acos(np.clip((np.trace(c) - 1.0) / 2.0, -1.0, 1.0))
    axis = np.array((c[1, 2] - c[2, 1], c[2, 0] - c[0, 2], c[0, 1] - c[1, 0]))
    return axis / (2.0 * math.sin(angle)), angle


def _drawn(panel: Any, result: SimulationResult) -> np.ndarray:
    """The y data of the three lines the panel draws, one column per line."""
    ax = Figure().subplots()
    panel.draw(ax, [result], "single")
    assert len(ax.lines) == 3
    return np.column_stack([line.get_ydata() for line in ax.lines])


def _single_sample(q: np.ndarray) -> SimulationResult:
    satellite = SatelliteResult(np.array([0.0]), {"satellite_attitude": q[None, :]}, {})
    return SimulationResult(2461000.5, 1, "Python", {"sat_000": satellite})


ATTITUDES = {
    "roll+20": (math.radians(20.0), 0.0, 0.0),
    "pitch+15": (0.0, math.radians(15.0), 0.0),
    "yaw+10": (0.0, 0.0, math.radians(10.0)),
    "yaw-10": (0.0, 0.0, math.radians(-10.0)),
    "general": (0.4, -0.3, 1.1),
}


@pytest.mark.parametrize("hemisphere", (1.0, -1.0), ids=("qw+", "qw-"))
@pytest.mark.parametrize("angles", ATTITUDES.values(), ids=ATTITUDES.keys())
def test_attitude_plots_match_closed_form_body_from_gcrf(
    angles: tuple[float, float, float], hemisphere: float
) -> None:
    roll, pitch, yaw = angles
    c_body_from_gcrf = _r1(roll) @ _r2(pitch) @ _r3(yaw)
    q = _q_body_from_gcrf_321(roll, pitch, yaw)
    np.testing.assert_allclose(quaternion_to_dcm(q), c_body_from_gcrf, atol=1e-14)
    axis, angle = _principal_axis_angle(c_body_from_gcrf)
    # q and -q are the same attitude and must draw the same values.
    result = _single_sample(hemisphere * q)

    np.testing.assert_allclose(_drawn(EulerAnglePlot(), result)[0], angles, atol=1e-12)
    np.testing.assert_allclose(
        _drawn(MRPPlot(), result)[0], axis * math.tan(angle / 4.0), atol=1e-12
    )
    np.testing.assert_allclose(
        _drawn(RodriguezPlot(), result)[0], axis * math.tan(angle / 2.0), atol=1e-12
    )


def _spin(backend: str, rate: float) -> SimulationResult:
    """Torque-free spin about the principal body z axis from the identity attitude."""
    initial = State(
        attitude=AttitudeState(
            orientation=np.array((1.0, 0.0, 0.0, 0.0)), rates=np.array((0.0, 0.0, rate))
        ),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    return simulate(
        Satellite(
            geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
        ),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        initial,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=17.5, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(satellite_attitude=True),
    )


@pytest.mark.parametrize("sign", (1.0, -1.0), ids=("+z", "-z"))
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_attitude_plots_follow_simulated_spin_about_body_z(backend: str, sign: float) -> None:
    """A spin about z at rate w yaws the body by w t, with the sign of w."""
    rate = sign * 0.01
    result = _spin(backend, rate)
    times = np.asarray(result.satellites["sat_000"].times_s, dtype=float)
    np.testing.assert_allclose(times[-1], 17.5)
    yaw = rate * times
    zeros = np.zeros_like(yaw)

    euler = _drawn(EulerAnglePlot(), result)
    mrp = _drawn(MRPPlot(), result)
    rodrigues = _drawn(RodriguezPlot(), result)
    np.testing.assert_allclose(euler, np.column_stack((zeros, zeros, yaw)), atol=1e-9)
    np.testing.assert_allclose(mrp, np.column_stack((zeros, zeros, np.tan(yaw / 4.0))), atol=1e-9)
    np.testing.assert_allclose(
        rodrigues, np.column_stack((zeros, zeros, np.tan(yaw / 2.0))), atol=1e-9
    )

    # The end values quoted in the docs, with their sign.
    np.testing.assert_allclose(np.degrees(euler[-1, 2]), sign * 10.027, atol=5e-4)
    np.testing.assert_allclose(mrp[-1, 2], sign * 0.04378, atol=5e-6)
    np.testing.assert_allclose(rodrigues[-1, 2], sign * 0.08772, atol=5e-6)
