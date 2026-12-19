"""Estimator torque prediction uses the nominal spacecraft throughout a draw."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF

BACKENDS = ("Python", "C", "Rust")
UNIT = np.array([1.0, 0.0, 0.0, 0.0])
STEP = 0.01


def _design(torque: str) -> g.Satellite:
    estimator = AttitudeMEKF(
        UNIT, np.zeros(3), 1e-6 * np.eye(6), 0.0, disturbance_torques=(torque,)
    )
    panel = g.SatellitePanel((0.2, 0, 0), (0, 0, 0), (0.3, 0.6), cd=2.2)
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05]), [panel]),
        g.ADCSSubsystem(estimator=estimator, N=1),
    )


def _run(
    backend: str,
    design: g.Satellite,
    config: g.MCConfig,
    environment: g.Environment,
    dynamics: g.DynamicsConfig,
    model: object = None,
) -> tuple[np.ndarray, np.ndarray]:
    state = g.State(
        g.AttitudeState(UNIT, np.zeros(3)),
        g.OrbitalState.from_cartesian((6_778_137, 0, 0), (0, 0, 7600), 2460442.75),
    )
    results = g.simulate_mc(
        design,
        environment,
        dynamics,
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(STEP), tf=STEP, progress=False),
        config,
        backend=backend,
        model_satellite=model,
        n_runs=1,
        max_workers=1,
        seed=42,
        resultsformat=g.ResultsFormat(estimated_rate=True, satellite_rate=True),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )
    assert not results.failures, results.failures
    fields = results[0].satellites["sat_000"].fields
    return fields["estimated_rate"][-1], fields["satellite_rate"][-1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_drag_prediction_uses_nominal_panel(backend: str) -> None:
    env = g.Environment(atmosphere=g.SMADAtmosphere([300.0, 500.0], [1e-9, 1e-11]))
    # Isolate the predicted drag with an otherwise torque-free plant.
    dyn = g.DynamicsConfig(forces=[], torques=[])
    cfg = g.MCConfig(cd=lambda _: 4.4)
    fixed, actual = _run(backend, _design("drag"), cfg, env, dyn)
    calibrated, _ = _run(backend, _design("drag"), cfg, env, dyn, "as_built")
    # At 400 km the density is about 1e-10 kg/m³. Drag along -Z acts at +0.2 m on X.
    rate = STEP * 0.2 * 0.5 * 1e-10 * 2.2 * 0.3 * 0.6 * 7600**2 / 0.06
    assert fixed[1] == pytest.approx(rate, rel=3e-5)
    assert calibrated[1] == pytest.approx(2 * rate, rel=3e-5)
    np.testing.assert_array_equal(actual, np.zeros(3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_drawn_residual_dipole_only_changes_plant(backend: str) -> None:
    env = g.Environment(magnetic_field=g.IGRF14())
    dyn = g.DynamicsConfig(forces=[], torques=[StaticResidualDipoleModel(np.zeros(3))])
    cfg = g.MCConfig(residual_dipole=lambda _: np.array([1.0, 0.0, 0.0]))
    fixed, actual = _run(backend, _design("residual_dipole"), cfg, env, dyn)
    calibrated, _ = _run(backend, _design("residual_dipole"), cfg, env, dyn, "as_built")
    np.testing.assert_array_equal(fixed, np.zeros(3))
    assert abs(actual[1]) > 1e-6
    np.testing.assert_allclose(calibrated, actual, atol=1e-11)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("draw", [False, True])
def test_explicit_dipole_beats_the_design_and_draw(backend: str, draw: bool) -> None:
    env = g.Environment(magnetic_field=g.IGRF14())
    dyn = g.DynamicsConfig(torques=[StaticResidualDipoleModel(np.array([1.0, 0.0, 0.0]))])
    cfg = g.MCConfig(residual_dipole=lambda _: [2.0, 0.0, 0.0]) if draw else g.MCConfig()
    sat = _design("residual_dipole")
    predicted, actual = _run(backend, sat, cfg, env, dyn, g.with_model_dipole(sat, np.zeros(3)))
    np.testing.assert_array_equal(predicted, np.zeros(3))
    assert abs(actual[1]) > 1e-6
    nominal, _ = _run(backend, sat, cfg, env, dyn)
    np.testing.assert_allclose(nominal, actual / (2 if draw else 1), atol=1e-11)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bias", [0.005, -0.01])
def test_thruster_switch_preserves_command_even_when_no_thrust_is_delivered(
    backend: str, bias: float
) -> None:
    sat = _design("thruster")
    sat.adcs.thrusters = [
        g.Thruster(
            position=(0.0, 0.1, 0.0), orientation=(1.0, 0.0, 0.0), thrust=0.01, isp=220.0, bias=bias
        )
    ]
    sat.adcs.state_machine = ADCSStateMachine(
        initial="burn",
        modes=[
            ADCSMode(name="burn", actuators={"Thruster": True}),
            ADCSMode(name="coast", actuators={"Thruster": False}),
        ],
        timeline=[(STEP, "coast")],
    )
    fixed, actual = _run(
        backend, sat, g.MCConfig(), g.Environment(), g.DynamicsConfig(forces=[], torques=[])
    )
    # The predictor sees the commanded burn, even if a bias cancels the thrust.
    assert fixed[2] == pytest.approx(-STEP * 0.1 * 0.01 / 0.05)
    assert actual[2] == pytest.approx(-STEP * 0.1 * (0.01 + bias) / 0.05)
