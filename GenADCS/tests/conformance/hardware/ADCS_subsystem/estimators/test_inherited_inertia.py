"""Inherited and deliberately different inertias through simulate()."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import StaticGravityGradientModel

from ._plain_propagation_scenarios import BACKENDS, IDENTITY, estimator, orbit

RATE = np.array([0.03, -0.01, 0.04])


def _run(backend, inertia, *, model=None, override=None):
    geometry = g.SatelliteGeometry(4.0, inertia)
    mekf = estimator(
        "AttitudeMEKF", IDENTITY, RATE, 1e-6, 1e-8,
        inertia=override, disturbance_torques=("gravity_gradient",),
    )
    assumed = None if model is None else g.Satellite(g.SatelliteGeometry(4.0, model))
    return g.simulate(
        g.Satellite(geometry, g.ADCSSubsystem(estimator=mekf)),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[StaticGravityGradientModel(geometry)]),
        g.State(g.AttitudeState(IDENTITY, RATE), orbit()),
        g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=2.0, progress=False),
        onboard_inputs=g.OnboardInputs(orbit="ideal"),
        backend=backend,
        model_satellite=assumed,
        resultsformat=g.ResultsFormat(
            N=1, satellite_rate=True, estimated_rate=True, gravity_gradient_torque=True,
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_plant_and_inherited_filter_use_the_same_symmetric_inertia(backend):
    raw = np.diag([0.1, 0.12, 0.08])
    raw[0, 1], raw[1, 0] = 0.01, 0.01000001
    original = raw.copy()
    mean = (raw + raw.T) / 2
    run = _run(backend, raw)
    np.testing.assert_array_equal(raw, original)
    reference = _run(backend, mean)
    np.testing.assert_array_equal(run.satellite_rate, reference.satellite_rate)
    np.testing.assert_array_equal(run.estimated_rate, reference.estimated_rate)
    np.testing.assert_array_equal(run.gravity_gradient_torque, reference.gravity_gradient_torque)
    # At t=0 the radial direction is +x, so only the averaged J_yx enters.
    torque_z = 3 * 3.986004415e14 / 6_878_137.0**3 * mean[1, 0]
    np.testing.assert_allclose(run.gravity_gradient_torque[0, 2], torque_z, rtol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("explicit", [False, True], ids=["model", "override"])
def test_assumed_sphere_does_not_change_the_plant(backend, explicit):
    """An unobserved sphere has zero gravity-gradient and gyroscopic torques."""
    truth = np.diag([0.1, 0.12, 0.08])
    baseline = _run(backend, truth)
    sphere = 0.1 * np.eye(3)
    if explicit:
        # The filter's own override takes priority over the assumed satellite.
        model = np.diag([0.12, 0.1, 0.08])
    else:
        model = sphere.copy()
        model[0, 1], model[1, 0] = 1e-9, -1e-9
    original = model.copy()
    run = _run(backend, truth, model=model, override=sphere if explicit else None)
    np.testing.assert_array_equal(model, original)
    np.testing.assert_array_equal(run.satellite_rate, baseline.satellite_rate)
    np.testing.assert_allclose(run.estimated_rate[-1], RATE, rtol=0, atol=1e-14)
    assert np.linalg.norm(run.satellite_rate[-1] - RATE) > 1e-4
    assert np.linalg.norm(baseline.estimated_rate[-1] - RATE) > 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_reject_large_geometry_asymmetry_before_averaging(backend):
    invalid = np.diag([0.1, 0.12, 0.08])
    invalid[0, 1], invalid[1, 0] = 0.01, -0.01
    with pytest.raises(ValueError, match="geometry.inertia must be symmetric"):
        _run(backend, np.eye(3), model=invalid)
