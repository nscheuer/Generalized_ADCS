"""Truth wheel torque errors and the filter's assumed command uncertainty."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS as g

BACKENDS = ("Python", "C", "Rust")
DT = 0.5


def _satellite(*, bias=0.0, noise=0.0, estimator=None):
    wheels = [
        g.ReactionWheel((0, 0, 0), (1, 0, 0), 0.01, 0.1, 1.0),
        g.ReactionWheel((0, 0, 0), (0, 0, 1), 0.01, 0.1, 1.0, bias=bias, noise=noise),
    ]
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(reaction_wheels=wheels, estimator=estimator),
    )


@pytest.fixture
def inputs():
    state = g.State(
        g.AttitudeState([1, 0, 0, 0], [0, 0, 0]),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7546, 0], 2460000.5),
        g.WheelMomentumState(wheel_momentum=[0.0, 0.0]),
    )
    solver = g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=DT, progress=False)
    return g.Environment(), g.DynamicsConfig(), state, solver


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "bias, noise, field", [(-0.01, 0, "bias"), (0, 0.02, "noise"), (-0.01, 0.02, "bias")]
)
def test_unsupported_wheel_torque_errors(inputs, backend, bias, noise, field):
    sat = _satellite(bias=bias, noise=noise)
    message = f"ReactionWheel[1].{field} is not implemented for simulated wheel torque."
    with pytest.raises(NotImplementedError) as error:
        g.simulate(sat, *inputs, backend=backend)
    assert str(error.value) == message

    env, dyn, state, solver = inputs
    split = g.Solver(
        orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
        attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
        tf=DT, progress=False,
    )
    with pytest.raises(NotImplementedError) as error:
        g.simulate(sat, env, dyn, state, split, backend=backend)
    assert str(error.value) == message

    fleet = ([_satellite(), sat], env, dyn, [state, state], solver)
    with pytest.raises(NotImplementedError) as error:
        g.simulate_constellation(*fleet, backend=backend)
    assert str(error.value) == message
    for args in ((sat, *inputs), fleet):
        result = g.simulate_mc(*args, backend=backend, n_runs=1)
        assert not result.runs
        assert [(f["error"], f["message"]) for f in result.failures] == [
            ("NotImplementedError", message)
        ]


@pytest.mark.parametrize("package", ["python", "cpp", "rust"])
def test_standalone_step_rejects_wheel_noise(inputs, package):
    propagators = import_module(f"GenADCS.backends.{package}.propagation.coupled_propagators")
    env, dyn, state, _ = inputs
    with pytest.raises(NotImplementedError, match=r"ReactionWheel\[1\]\.noise"):
        propagators.CoupledRK4Propagator(DT).step(state, _satellite(noise=0.02), env, dyn)


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_has_no_wheel_bias_and_requires_valid_noise(inputs, backend):
    model = _satellite(bias=0.01)
    with pytest.raises(NotImplementedError, match=r"ReactionWheel\[1\]\.bias"):
        g.simulate(_satellite(), *inputs, backend=backend, model_satellite=model)
    model.adcs.reaction_wheels[1].bias = 0.0
    model.adcs.reaction_wheels[1].noise = np.nan
    with pytest.raises(ValueError, match=r"ReactionWheel\[1\]\.noise"):
        g.simulate(_satellite(), *inputs, backend=backend, model_satellite=model)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("override", [None, 0.0, 0.03])
@pytest.mark.parametrize("source", ["truth", "model", "estimator", "fleet"])
def test_wheel_uncertainty_only_changes_filter_covariance(
    inputs: tuple[g.Environment, g.DynamicsConfig, g.State, g.CoupledSolver],
    backend: str,
    override: float | None,
    source: str,
):
    # No sensors or commands. A held torque error over one step contributes
    # (sigma * dt / J_bus_zz)^2 to the z rate variance, with J_bus_zz = 1 - 0.01.
    estimator = g.AttitudeMEKF(
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1e-4 * np.eye(6), 0.0,
        control_noise=None if override is None else np.array([0.0, override]),
    )
    truth, model = _satellite(estimator=estimator), _satellite(noise=0.02)
    fmt = g.ResultsFormat(estimated_covariance=True, satellite_rate=True)
    if source == "fleet":
        env, dyn, state, solver = inputs
        run = g.simulate_constellation(
            truth, env, dyn, [state], solver,
            backend=backend, model_satellites=[model], resultsformat=fmt,
            onboard_inputs=g.OnboardInputs(wheel_momentum="ideal"),
        )
    else:
        options: dict[str, Any] = {}
        if source == "estimator":
            options["estimator_models"] = [(estimator, model)]
        elif source == "model":
            options["model_satellite"] = model
        run = g.simulate(
            truth,
            *inputs,
            backend=backend,
            resultsformat=fmt,
            **options,
            onboard_inputs=g.OnboardInputs(wheel_momentum="ideal"),
        )
    result = run.satellites["sat_000"]
    default = 0.0 if source == "truth" else 0.02
    sigma = default if override is None else override
    variance = result.estimated_covariance.reshape(-1, 6, 6)[:, 5, 5]
    assert variance[1] - variance[0] == pytest.approx((sigma * DT / 0.99) ** 2)
    np.testing.assert_array_equal(result.satellite_rate, 0.0)
