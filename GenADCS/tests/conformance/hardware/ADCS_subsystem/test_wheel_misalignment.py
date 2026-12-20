"""Wheel misalignment is rejected; a tilted real axis with a nominal model axis runs."""

import numpy as np
import pytest

import GenADCS as g

BACKENDS = ("Python", "C", "Rust")
DT = 0.5
NOMINAL = (0.0, 0.0, 1.0)
# The nominal +Z axis rotated by 0.01 rad about body X.
TILTED = (0.0, -float(np.sin(0.01)), float(np.cos(0.01)))
MESSAGE = (
    "ReactionWheel[1].misalignment is not implemented. Set orientation to the actual "
    "spin axis in body coordinates and leave misalignment at (0, 0, 0). To model a "
    "misaligned wheel, give the real satellite the tilted orientation and keep the "
    "nominal axis in the filter's model satellite (model_satellite or estimator_models)."
)


def _satellite(
    axis: tuple[float, float, float] = NOMINAL,
    misalignment: tuple[float, float, float] = (0.0, 0.0, 0.0),
    estimator: g.AttitudeMEKF | None = None,
) -> g.Satellite:
    wheels = [
        g.ReactionWheel((0, 0, 0), (1, 0, 0), 0.01, 0.1, 1.0),
        g.ReactionWheel((0, 0, 0), axis, 0.01, 0.1, 1.0, misalignment=misalignment),
    ]
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        adcs=g.ADCSSubsystem(reaction_wheels=wheels, estimator=estimator),
    )


def _inputs(
    steps: int = 1,
) -> tuple[g.Environment, g.DynamicsConfig, g.State, g.CoupledSolver]:
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7546, 0], 2460000.5),
        g.WheelMomentumState(wheel_momentum=[0.0, 0.05]),
    )
    solver = g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=steps * DT, progress=False)
    return g.Environment(), g.DynamicsConfig(), state, solver


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ["truth", "model"])
def test_nonzero_wheel_misalignment_is_rejected_with_modelling_advice(
    backend: str, where: str
) -> None:
    tilted = _satellite(misalignment=(0.01, 0.0, 0.0))
    with pytest.raises(NotImplementedError) as error:
        if where == "truth":
            g.simulate(tilted, *_inputs(), backend=backend)
        else:
            g.simulate(_satellite(), *_inputs(), backend=backend, model_satellite=tilted)
    assert str(error.value) == MESSAGE


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("source", ["model_satellite", "estimator_models"])
def test_tilted_real_wheel_with_nominal_model_wheel_runs(backend: str, source: str) -> None:
    estimator = g.AttitudeMEKF(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1e-4 * np.eye(6), 0.0)
    truth, model = _satellite(TILTED, estimator=estimator), _satellite(NOMINAL)
    onboard = g.OnboardInputs(wheel_momentum="ideal")
    fmt = g.ResultsFormat(satellite_rate=True)
    if source == "model_satellite":
        result = g.simulate(
            truth,
            *_inputs(steps=4),
            backend=backend,
            resultsformat=fmt,
            model_satellite=model,
            onboard_inputs=onboard,
        )
    else:
        result = g.simulate(
            truth,
            *_inputs(steps=4),
            backend=backend,
            resultsformat=fmt,
            estimator_models=[(estimator, model)],
            onboard_inputs=onboard,
        )
    rates = np.asarray(result.satellites["sat_000"].satellite_rate)
    assert rates.shape[0] == 5
    assert np.all(np.isfinite(rates))
