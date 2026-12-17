"""Check reference frames, body rates and units independently of propagation."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import DynamicsConfig, Environment, Satellite, SatelliteGeometry
from GenADCS.backends.python.helpers.math.frames.conversions import (
    ecef_to_gcrf_matrix,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    CoordinateFMCGoal,
    CoordinateGoal,
    NadirGoal,
    TwoVectorGoal,
    VectorGoal,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.goals import (
    _fmc_geometry as _fmc,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    _prepare,
)

JD = 2451545.0


@pytest.fixture
def orbit():
    env = Environment()
    rt = _prepare(
        Satellite(SatelliteGeometry(4.0, np.eye(3) * 0.1)), env, DynamicsConfig()
    )
    radius = 7e6
    n = np.sqrt(env.planetary_body.gravitational_parameter / radius**3)
    state = np.array(
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, radius, 0.0, 0.0, 0.0, radius * n, 0.0]
    )
    return state, rt, n


def _rotation(q):
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-13, rtol=0)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 2.0, -3.0)])
@pytest.mark.parametrize("roll", [True, False])
def test_circular_nadir_goal(orbit, axis, roll):
    state, rt, n = orbit
    q, rate = NadirGoal(boresight=axis, constrain_roll=roll).reference(state, JD, rt)
    rot = _rotation(q)
    np.testing.assert_allclose(
        rot.apply([-1.0, 0.0, 0.0]),
        np.array(axis) / np.linalg.norm(axis),
        rtol=0,
        atol=2e-14,
    )
    np.testing.assert_allclose(rate, rot.apply([0.0, 0.0, n]), rtol=0, atol=2e-15)
    if roll and axis == (0.0, 0.0, 1.0):
        np.testing.assert_allclose(
            rot.apply([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0], rtol=0, atol=2e-14
        )


@pytest.mark.parametrize("which", ["two", "roll", "free"])
def test_nonorthogonal_scaled_directions(orbit, which):
    state, rt, _ = orbit
    want = Rotation.from_rotvec([0.4, -0.7, 0.2])
    inertial = np.array([[2.0, -1.0, 0.0], [3.0, 1.0, 2.0]])
    body = want.apply(inertial) * np.array([[1.5], [0.2]])
    if which == "two":
        goal = TwoVectorGoal(inertial, body)
    else:
        goal = VectorGoal(
            inertial[0],
            body[0],
            inertial_roll=inertial[1],
            body_roll=body[1],
            constrain_roll=which == "roll",
        )
    q, rate = goal.reference(state, JD, rt)
    rot = _rotation(q)
    np.testing.assert_array_equal(rate, np.zeros(3))
    if which == "free":
        a = inertial[0] / np.linalg.norm(inertial[0])
        b = body[0] / np.linalg.norm(body[0])
        np.testing.assert_allclose(rot.apply(a), b, rtol=0, atol=2e-14)
        np.testing.assert_allclose(
            rot.magnitude(), np.arccos(a @ b), rtol=0, atol=2e-14
        )
    else:
        assert (rot * want.inv()).magnitude() < 2e-14


@pytest.mark.parametrize("level", [1, 2, 2.5, 10, 11])
def test_ground_target_units_and_fmc_tilt(orbit, level):
    state, rt, _ = orbit
    target = CoordinateGoal(0.0, 90.0, alt_km=1.5)
    np.testing.assert_allclose(
        target.target_ecef_m, [0.0, 6379637.0, 0.0], rtol=0, atol=1e-8
    )
    q, rate = CoordinateFMCGoal(0.0, 90.0, alt_km=1.5, fmc_level=level).reference(
        state, JD, rt
    )
    z_inertial = _rotation(q).inv().apply([0.0, 0.0, 1.0])
    assert np.isfinite(rate).all()
    # The boresight points at the aim point of the forward-motion-compensation
    # definition (the target carried to the slowed sub-point travel), or falls
    # back to nadir when that aim point leaves the pass window.
    position, velocity = state[7:10], state[10:13]
    e0 = np.asarray(ecef_to_gcrf_matrix(JD, JD), dtype=np.float64)
    surface = _fmc.unit(_fmc.geodetic_to_earth_fixed(0.0, 90.0))
    target_point = (_fmc.surface_radius(surface) + 1500.0) * surface

    rate_mean = np.sqrt(rt.mu / np.linalg.norm(position) ** 3)

    def orbit_of(time):
        angle = rate_mean * time
        radius = np.linalg.norm(position)
        return (
            np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0]),
            np.array([-radius * rate_mean * np.sin(angle),
                      radius * rate_mean * np.cos(angle), 0.0]),
        )

    t_closest = _fmc.closest_approach_time(target_point, e0, orbit=orbit_of)
    aim_fixed = _fmc.aim_point(
        0.0, float(level), target_point, t_closest, e0, orbit=orbit_of
    )
    z_aim = _fmc.unit(e0 @ aim_fixed - position)
    z_nadir = -_fmc.unit(position)
    assert (
        np.abs(z_inertial - z_aim).max() < 1e-9
        or np.abs(z_inertial - z_nadir).max() < 1e-12
    )


@pytest.mark.parametrize("bad", [0, -1, True])
def test_invalid_fmc_levels(bad):
    with pytest.raises(ValueError, match="fmc_level"):
        CoordinateFMCGoal(0.0, 0.0, fmc_level=bad)


def test_undefined_roll_and_zero_direction_are_rejected():
    with pytest.raises(ValueError, match="parallel"):
        TwoVectorGoal(
            [[0.0, 1.0, 0.0], [0.0, -2.0, 0.0]], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        )
    with pytest.raises(ValueError, match="parallel"):
        VectorGoal([1.0, 0.0, 0.0], constrain_roll=True)
    with pytest.raises(ValueError, match="boresight"):
        NadirGoal(boresight=np.zeros(3))
