"""Tilted panel in a rotated body, with its centroid off the center of mass."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

import GenADCS as g
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel

JD = 2457754.5
R = np.array([6_778_136.3, 0.0, 0.0])  # SMAD altitude 400 km
V = np.array([0.0, -7400.0, -2000.0])
Q = np.array([0.5, -0.5, -0.5, -0.5])
ANGLES = (0.2, -0.45, 0.67)
CENTROID = (0.2, -0.1, 0.05)
COM = (0.01, 0.02, -0.015)
BODY_FROM_I = Rotation.from_quat(Q[[1, 2, 3, 0]])
NORMAL_I = BODY_FROM_I.inv().apply(Rotation.from_euler("xyz", ANGLES).apply([0, 0, 1]))
AREA = 0.3 * 0.6


def _geometry(api: Any) -> Any:
    panel = api.SatellitePanel(
        orientation=ANGLES,
        position=CENTROID,
        dimensions=(0.3, 0.6),
        eta_s=0.35,
        eta_d=0.2,
        eta_a=0.45,
        cd=2.2,
    )
    return api.SatelliteGeometry(4.0, np.eye(3), panels=[panel], center_of_mass=COM)


def _drag(r: np.ndarray, v: np.ndarray, density: float) -> np.ndarray:
    relative = v - np.cross([0, 0, 7.292115e-5], r)
    normal_speed = max(0.0, float(NORMAL_I @ relative))
    return -0.5 * density * 2.2 * AREA * normal_speed * relative


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_rotated_drag_and_oblique_reflection(backend: str) -> None:
    base = f"GenADCS.backends.{backend}"
    geometry = _geometry(import_module(f"{base}.hardware"))
    env = import_module(f"{base}.environment")
    drag = import_module(f"{base}.dynamics.drag_model")
    srp = import_module(f"{base}.dynamics.srp_model")
    environment = env.Environment(
        ephemeris=env.DE421(), atmosphere=env.SMADAtmosphere()
    )
    arm = np.subtract(CENTROID, COM)

    drag_args = (R, V, Q, JD, environment)
    expected_drag = _drag(R, V, 3.29e-12)  # default table node
    np.testing.assert_allclose(
        drag.ProjectedAreaDragForceModel(geometry).evaluate(*drag_args),
        expected_drag,
        atol=1e-16,
        rtol=0,
    )
    np.testing.assert_allclose(
        drag.ProjectedAreaDragTorqueModel(geometry).evaluate(*drag_args),
        np.cross(arm, BODY_FROM_I.apply(expected_drag)),
        atol=1e-16,
        rtol=0,
    )

    # Skyfield 1.55, geometric DE421 Sun relative to Earth at 2017-01-01 UTC.
    to_sun = np.array([26871880071.952557, -132697684259.5686, -57525505283.458565]) - R
    distance = np.linalg.norm(to_sun)
    direction = to_sun / distance
    cosine = NORMAL_I @ direction
    assert 0.0 < cosine < 1.0
    pressure = 1361.0 / 299_792_458.0 * (149_597_870_700.0 / distance) ** 2
    # Momentum transferred by absorption, specular and Lambertian reflection.
    absorbed = 0.45 * direction
    reflected = 0.35 * 2 * cosine * NORMAL_I
    diffuse = 0.2 * (direction + (2 / 3) * NORMAL_I)
    expected_srp = -pressure * AREA * cosine * (absorbed + reflected + diffuse)
    srp_args = (R, Q, JD, environment)
    np.testing.assert_allclose(
        srp.ProjectedAreaSRPForceModel(geometry).evaluate(*srp_args),
        expected_srp,
        atol=1e-15,
        rtol=0,
    )
    np.testing.assert_allclose(
        srp.ProjectedAreaSRPTorqueModel(geometry).evaluate(*srp_args),
        np.cross(arm, BODY_FROM_I.apply(expected_srp)),
        atol=1e-15,
        rtol=0,
    )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("solver", ("rk4", "dop853"))
def test_drag_orbit_with_fixed_attitude(backend: str, solver: str) -> None:
    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        r, v = state[:3], state[3:]
        radius = np.linalg.norm(r)
        # The two density nodes define a factor of ten per 100 km.
        density = 1e-11 * 10 ** ((6_778_136.3 - radius) / 100_000)
        acceleration = -3.986004415e14 * r / radius**3 + _drag(r, v, density) / 4
        return np.concatenate((v, acceleration))

    times = np.arange(0, 61, 15)
    reference = solve_ivp(
        rhs,
        (0, 60),
        np.concatenate((R, V)),
        t_eval=times,
        method="DOP853",
        rtol=1e-13,
        atol=1e-12,
    )
    assert reference.success
    geometry = _geometry(g)
    propagator = (
        g.CoupledRK4Propagator(0.5)
        if solver == "rk4"
        else g.CoupledDOP853Propagator(0.5, rtol=1e-13, max_step=0.5)
    )
    result = g.simulate(
        g.Satellite(geometry),
        g.Environment(atmosphere=g.SMADAtmosphere([300, 500], [1e-10, 1e-12])),
        g.DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry)], torques=[]),
        g.State(
            g.AttitudeState(Q, [0.0, 0.0, 0.0]),
            g.OrbitalState.from_cartesian(R, V, JD),
        ),
        g.CoupledSolver(propagator, tf=60.0, progress=False),
        backend=backend,
        resultsformat=g.ResultsFormat(
            N=30, satellite_position=True, satellite_velocity=True
        ),
    ).satellites["sat_000"]
    np.testing.assert_allclose(result.times_s, times, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        result.fields["satellite_position"], reference.y[:3].T, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(
        result.fields["satellite_velocity"], reference.y[3:].T, atol=1e-8, rtol=0
    )
