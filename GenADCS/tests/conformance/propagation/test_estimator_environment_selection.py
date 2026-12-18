"""Estimator-only torques must not silently substitute a built-in environment."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.dynamics import BodyFixedForceModel
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _vacuum(*_args: object, **_kwargs: object) -> float:
    return 0.0


def _shifted_sun(*_args: object, **_kwargs: object) -> np.ndarray:
    return np.array([0, 0, 1.5e11])


def _state() -> g.State:
    return g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian((6_778_137, 0, 0), (0, 0, 7600), 2460442.75),
    )


def _satellite(torque: str, mode: bool = False) -> g.Satellite:
    estimator = AttitudeMEKF(
        IDENTITY, np.zeros(3), 1e-6 * np.eye(6), 0.0, disturbance_torques=(torque,)
    )
    if mode:
        machine = ADCSStateMachine(
            initial="coast",
            modes=[ADCSMode("coast"), ADCSMode("predict", estimator=estimator)],
            timeline=[(1.0, "predict")],
        )
        adcs = g.ADCSSubsystem(state_machine=machine, N=1)
    else:
        adcs = g.ADCSSubsystem(estimator=estimator, N=1)
    panel = g.SatellitePanel((0.2, 0, 0), (0, 0, 0), (0.3, 0.6), cd=2.2)
    return g.Satellite(g.SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05]), [panel]), adcs)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ("subsystem", "mode", "fleet"))
@pytest.mark.parametrize("torque", ("drag", "srp"))
def test_estimator_cannot_ignore_a_custom_environment(
    backend: str, where: str, torque: str
) -> None:
    """Only the estimator uses the supplied model. A later mode still needs validation."""
    if torque == "drag":
        vacuum = type("NRLMSISE00", (g.NRLMSISE00,), {"density": _vacuum})
        environment = g.Environment(atmosphere=vacuum())
        field = "atmosphere"
    else:
        shifted = type("DE421", (g.DE421,), {"sun_position_eci": _shifted_sun})
        environment = g.Environment(ephemeris=shifted())
        field = "ephemeris"
    satellite = _satellite(torque, where == "mode")
    solver = g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False)
    dynamics = g.DynamicsConfig()
    with pytest.raises(ValueError, match=rf"environment\.{field}"):
        if where == "fleet":
            other = g.Satellite(satellite.geometry)
            g.simulate_constellation(
                [other, satellite],
                environment,
                dynamics,
                [_state(), _state()],
                solver,
                backend=backend,
            )
        else:
            g.simulate(satellite, environment, dynamics, _state(), solver, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimator_drag_keeps_the_default_density_when_atmosphere_is_absent(
    backend: str,
) -> None:
    """Estimator-only drag defaults to NRLMSISE-00 at 150/150/4 when no atmosphere is supplied."""
    solver = g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False)

    def predict(environment: g.Environment) -> np.ndarray:
        rate = (
            g.simulate(
                _satellite("drag"),
                environment,
                g.DynamicsConfig(),
                _state(),
                solver,
                backend=backend,
                resultsformat=g.ResultsFormat(estimated_rate=True),
                onboard_inputs=OnboardInputs(orbit="ideal"),
            )
            .satellites["sat_000"]
            .estimated_rate
        )
        assert rate is not None
        return rate

    implicit = predict(g.Environment())
    explicit = predict(g.Environment(atmosphere=g.NRLMSISE00(f107=150.0, f107a=150.0, ap=4.0)))
    assert implicit[-1, 1] > 0.0
    np.testing.assert_array_equal(implicit, explicit)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("where", ("subsystem", "mode", "fleet", "fleet-dop853", "fleet-split"))
@pytest.mark.parametrize(
    "day, estimated, expected",
    [
        (2460442.5, True, "interpolated or predicted"),
        (2460439.5, True, "space-weather record covers"),
        (2460442.5, False, None),
    ],
)
def test_estimator_only_drag_warns_once_for_weather(
    backend: str, where: str, day: float, estimated: bool, expected: str | None
) -> None:
    # The initial state is at JD 2460442.75. A one-day record either covers
    # every sample or has already expired. No plant uses drag.
    weather = g.SpaceWeather.from_arrays(day, [240.0], [230.0], [180.0], estimated=[estimated])
    environment = g.Environment(atmosphere=g.NRLMSISE00(space_weather=weather))
    if where == "fleet-split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.25)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.25)),
            tf=1.5,
            progress=False,
        )
    else:
        method = g.CoupledDOP853Propagator if where == "fleet-dop853" else g.CoupledRK4Propagator
        solver = g.CoupledSolver(method(0.25), tf=1.5, progress=False)
    active = _satellite("drag", mode=where == "mode")
    passive = g.Satellite(active.geometry)

    def weather_warnings(satellite: g.Satellite) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if where.startswith("fleet"):
                # Only later members need the record, and two consumers must
                # not issue the same warning twice.
                g.simulate_constellation(
                    [passive, satellite, satellite],
                    environment,
                    g.DynamicsConfig(),
                    [_state(), _state(), _state()],
                    solver,
                    backend=backend,
                    onboard_inputs=OnboardInputs(orbit="ideal"),
                )
            else:
                g.simulate(
                    satellite,
                    environment,
                    g.DynamicsConfig(),
                    _state(),
                    solver,
                    backend=backend,
                    onboard_inputs=OnboardInputs(orbit="ideal"),
                )
        return [str(w.message) for w in caught if "NRLMSISE00:" in str(w.message)]

    assert not weather_warnings(passive)
    messages = weather_warnings(active)
    if expected is None:
        assert not messages
    else:
        assert len(messages) == 1 and expected in messages[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unused_zonals_do_not_disable_other_forces(backend: str) -> None:
    """Omitting the zonal model need not make an orbit two-body."""
    force = np.array([1.0, 2.0, 0.0])
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        run = g.simulate(
            g.Satellite(g.SatelliteGeometry(4.0, np.eye(3))),
            g.Environment(j_gravity=g.J2()),
            g.DynamicsConfig(forces=[BodyFixedForceModel(force)]),
            _state(),
            g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False),
            backend=backend,
            resultsformat=g.ResultsFormat(environmental_force=True),
        ).satellites["sat_000"]
    np.testing.assert_array_equal(run.fields["environmental_force"][0], force)
    zonal = [str(m.message) for m in messages if "j_gravity" in str(m.message)]
    assert len(zonal) == 1 and "ZonalForceModel" in zonal[0]
    assert "two-body" not in zonal[0]


@pytest.mark.parametrize("source", ("python", "cpp", "rust"))
def test_python_predictor_uses_native_smad_table(source: str) -> None:
    """The plant has no drag. The estimator's +Z panel is offset along +X."""
    from importlib import import_module

    api = import_module(f"GenADCS.backends.{source}.environment")
    atmosphere = api.SMADAtmosphere([300.0, 500.0], [1e-9, 1e-11])
    step = 0.01
    result = g.simulate(
        _satellite("drag"),
        g.Environment(atmosphere=atmosphere),
        g.DynamicsConfig(),
        _state(),
        g.CoupledSolver(g.CoupledRK4Propagator(step), tf=step, progress=False),
        backend="Python",
        resultsformat=g.ResultsFormat(estimated_rate=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    ).satellites["sat_000"]
    # The tabulated profile changes by a decade per 100 km. The drag
    # component normal to the plate uses the squared normal speed.
    altitude_km = 6778.137 - 6378.1363
    density = 1e-9 * 10 ** (-(altitude_km - 300.0) / 100.0)
    normal_force = 0.5 * density * 2.2 * (0.3 * 0.6) * 7600.0**2
    expected = step * 0.2 * normal_force / 0.06
    assert result.estimated_rate is not None
    assert result.estimated_rate[-1, 1] == pytest.approx(expected, rel=2e-5)
