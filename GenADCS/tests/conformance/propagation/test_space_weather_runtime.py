"""Drag dynamics and drag-aware estimators need the daily record at runtime."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest


def test_only_drag_runtimes_pack_daily_indices(propagation_backend: SimpleNamespace) -> None:
    backend = propagation_backend
    module = f"GenADCS.backends.{backend.name}"
    prepare = import_module(
        f"{module}.propagation.coupled_propagators._coupled_dynamics"
    )._prepare
    models = import_module(f"{module}.dynamics")
    geometry = backend.hardware.SatelliteGeometry(5.0, np.eye(3))
    sat = backend.hardware.Satellite(geometry)
    weather = backend.environment.SpaceWeather.from_arrays(
        2460000.5, [150.0, 160.0], [130.0, 140.0], [7.0, 9.0]
    )
    model = backend.environment.NRLMSISE00(space_weather=weather, ap=31.0)
    env = backend.environment.Environment(atmosphere=model)
    runtime = prepare(sat, env, backend.config.DynamicsConfig())
    for column in (runtime.sw_f107, runtime.sw_f107a, runtime.sw_ap):
        assert column.shape == (0,) and column.dtype == np.float64
    np.testing.assert_array_equal(runtime.sw_pinned, [np.nan, np.nan, 31.0])
    np.testing.assert_array_equal(runtime.sw_fallback, [150.0, 150.0, 4.0])

    # Reusing the same environment for another member must retain its record.
    for dynamics in (
        backend.config.DynamicsConfig(forces=[models.ProjectedAreaDragForceModel(geometry)]),
        backend.config.DynamicsConfig(torques=[models.SentmanDragTorqueModel(geometry)]),
    ):
        active = prepare(sat, env, dynamics)
        assert active.sw_start_jd == 2460000.5
        np.testing.assert_array_equal(active.sw_f107, [150.0, 160.0])
        np.testing.assert_array_equal(active.sw_f107a, [130.0, 140.0])
        np.testing.assert_array_equal(active.sw_ap, [7.0, 9.0])
        with pytest.raises(ValueError, match="atmosphere"):
            prepare(sat, backend.environment.Environment(), dynamics)


def test_density_without_drag_uses_record_and_warns(propagation_backend: SimpleNamespace) -> None:
    backend = propagation_backend
    module = f"GenADCS.backends.{backend.name}"
    api = import_module(f"{module}.simulate")
    solver = import_module(f"{module}.solver")
    # Storm day 2024-05-11 at 00:00 UTC. Mark it estimated to check the
    # diagnostic warning even though there is no drag force or torque.
    jd = 2460441.5
    weather = backend.environment.SpaceWeather.from_arrays(
        jd, [223.4], [177.1], [271.0], estimated=[True]
    )
    env = backend.environment.Environment(
        atmosphere=backend.environment.NRLMSISE00(space_weather=weather)
    )
    # GCRF metres for geodetic (-30 deg, 150 deg, 400 km) at this epoch.
    position = [5547971.326527, 1908638.914133, -3383524.906389]
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        backend.state.OrbitalState.from_cartesian(position, [0.0, 7500.0, 0.0], jd),
    )
    with pytest.warns(UserWarning, match="interpolated or predicted"):
        result = api.simulate(
            backend.hardware.Satellite(backend.hardware.SatelliteGeometry(5.0, np.eye(3))),
            env,
            backend.config.DynamicsConfig(),
            state,
            solver.CoupledSolver(backend.propagation.CoupledRK4Propagator(1.0), tf=1.0),
            resultsformat=api.ResultsFormat(atmospheric_density=True),
        )
    # pymsis 0.13, version=0, from generate_space_weather_literals.py.
    density = result.satellites["sat_000"].fields["atmospheric_density"]
    assert density[0, 0] == pytest.approx(1.4198618843164201e-11, rel=1e-5, abs=0.0)


@pytest.mark.parametrize("where", ("subsystem", "later_mode"))
@pytest.mark.parametrize("propagation", ("constant_rate", "dynamics"))
def test_estimator_record_requirements(where: str, propagation: str) -> None:
    from GenADCS.backends.shared.space_weather import estimator_needs_drag

    estimator = SimpleNamespace(propagation=propagation, disturbance_torques=("drag",))
    adcs = SimpleNamespace(
        estimator=estimator if where == "subsystem" else None,
        state_machine=SimpleNamespace(
            modes=[
                SimpleNamespace(estimator=None),
                SimpleNamespace(estimator=estimator if where == "later_mode" else None),
            ]
        ),
    )
    assert estimator_needs_drag(adcs) is (propagation == "dynamics")
    estimator.disturbance_torques = ("srp",)
    assert not estimator_needs_drag(adcs)
