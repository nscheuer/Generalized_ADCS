"""Monte Carlo plant draws are independent of the hardware assumed in flight."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSMode, ADCSStateMachine
from GenADCS.tests.conformance.propagation.test_model_satellite import (
    BACKENDS,
    EPOCH_JD,
    KP,
    ROTOR,
)

UNIT = np.array([1.0, 0.0, 0.0, 0.0])
ANGLE = 0.2
START = np.array([np.cos(ANGLE / 2), np.sin(ANGLE / 2), 0.0, 0.0])
DESIGN = 0.04
DRAW = 0.05
LIMIT = 1e-5
TILT = np.deg2rad(3.0)


def _design(inertia: float = DESIGN, bias: float | None = None) -> g.Satellite:
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), ROTOR, 5e-3, 5e-2) for axis in np.eye(3)
    ]
    mode = ADCSMode(
        "point",
        goal=g.QuaternionGoal(UNIT),
        controller=g.AttitudeController(g.MRPFeedbackLinearized(kp=KP, kd=0.14)),
    )
    sensors = (
        []
        if bias is None
        else [
            g.Gyroscope(np.zeros(3), UNIT, UNIT, 10.0, 1e-8 * np.eye(3), np.array([bias, 0.0, 0.0]))
        ]
    )
    adcs = g.ADCSSubsystem(
        reaction_wheels=wheels,
        sensors=sensors,
        estimator=g.AttitudeMEKF(START, np.zeros(3), 1e-4 * np.eye(6), 0.0),
        state_machine=ADCSStateMachine("point", [mode]),
    )
    return g.Satellite(g.SatelliteGeometry(4.0, inertia * np.eye(3)), adcs)


def _run(
    backend: str, design: g.Satellite | list[g.Satellite], config: g.MCConfig, **kwargs: Any
) -> dict[str, dict[str, np.ndarray]]:
    state = g.State(
        g.AttitudeState(START, np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 6800.0, 3100.0], EPOCH_JD),
        g.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    results = g.simulate_mc(
        design,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        [state, state] if isinstance(design, list) else state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        config,
        n_runs=1,
        max_workers=1,
        backend=backend,
        seed=42,
        **kwargs,
        resultsformat=g.ResultsFormat(
            commanded_wheel_torque=True,
            reaction_wheel_torque=True,
            estimated_rate=True,
            gyroscope_reading=not isinstance(design, list) and bool(design.adcs.sensors),
        ),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    assert not results.failures, results.failures
    return {name: sat.fields for name, sat in results[0].satellites.items()}


def _request(inertia: float) -> float:
    # At rest, MRP feedback gives angular acceleration 4 Kp tan(a/4) / (1 + tan(a/4)^2).
    return (inertia - ROTOR) * 2 * KP * float(np.sin(ANGLE / 2))


@pytest.mark.parametrize("backend", BACKENDS)
def test_inertia_draw_changes_plant_only(backend: str) -> None:
    config = g.MCConfig(inertia=lambda _: DRAW * np.eye(3))
    for options, assumed in [({}, DESIGN), ({"model_satellite": "as_built"}, DRAW)]:
        fields = _run(backend, _design(), config, **options)["sat_000"]
        torque = _request(assumed)
        np.testing.assert_allclose(
            fields["commanded_wheel_torque"][0], [torque, 0.0, 0.0], atol=1e-15
        )
        # Dynamics prediction uses the onboard model's bus inertia.
        assert fields["estimated_rate"][1, 0] == pytest.approx(0.1 * torque / (assumed - ROTOR))
        # The plant always accelerates according to the drawn bus inertia.
        assert fields["satellite_rate"][1, 0] == pytest.approx(0.1 * torque / (DRAW - ROTOR))


def _tilt_and_limit(
    _rng: np.random.Generator, sat: g.Satellite, dyn: g.DynamicsConfig, state: g.State
) -> tuple[g.Satellite, g.DynamicsConfig, g.State]:
    x, y, z = sat.adcs.reaction_wheels
    x = replace(x, orientation=(float(np.cos(TILT)), float(np.sin(TILT)), 0.0), max_torque=LIMIT)
    return replace(sat, adcs=replace(sat.adcs, reaction_wheels=[x, y, z])), dyn, state


@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_draw_limits_delivered_torque_along_actual_axis(backend: str) -> None:
    fields = _run(backend, _design(), g.MCConfig(custom=_tilt_and_limit))["sat_000"]
    np.testing.assert_allclose(
        fields["commanded_wheel_torque"][0], [_request(DESIGN), 0.0, 0.0], atol=1e-15
    )
    actual = LIMIT * np.array([np.cos(TILT), np.sin(TILT), 0.0])
    np.testing.assert_allclose(fields["reaction_wheel_torque"][0], actual, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_drawn_gyro_bias_is_unknown_unless_calibrated(backend: str) -> None:
    config = g.MCConfig(sensor_biases={0: lambda _: np.array([0.003, 0.0, 0.0])})
    design = _design(bias=0.001)
    first_reading: np.ndarray | None = None
    for options, known in [
        ({}, 0.0),
        ({"model_satellite": design}, 0.001),
        ({"model_satellite": "as_built"}, 0.003),
    ]:
        fields = _run(backend, design, config, **options)["sat_000"]
        measured = fields["gyroscope_reading"][0].reshape(3)
        if first_reading is None:
            # The sampled gyro bias is present, whatever the filter was told.
            np.testing.assert_allclose(measured, [0.003, 0.0, 0.0], atol=6e-4)
            first_reading = measured
        else:
            np.testing.assert_array_equal(measured, first_reading)
        # The zero-rate prior has variance 1e-4, with gyro noise variance 1e-8.
        expected = (measured - [known, 0.0, 0.0]) * (1e-4 / (1e-4 + 1e-8))
        np.testing.assert_allclose(fields["estimated_rate"][0], expected, atol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_member_keeps_its_own_design(backend: str) -> None:
    config = g.MCConfig(inertia=lambda _: DRAW * np.eye(3))
    satellites = [_design(), _design(0.06)]
    for options, assumed in [
        ({}, (DESIGN, 0.06)),
        ({"model_satellites": satellites[::-1]}, (0.06, DESIGN)),
    ]:
        members = _run(backend, satellites, config, **options)
        for index, inertia in enumerate(assumed):
            command = members[f"sat_{index:03d}"]["commanded_wheel_torque"][0]
            np.testing.assert_allclose(command, [_request(inertia), 0.0, 0.0], atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_hardware_draw_cannot_mutate_design_or_other_draws(backend: str) -> None:
    design = _design()
    limits = (1e-5, 3e-5, 2e-5)
    draws = iter(limits)

    def change_wheel(
        _rng: np.random.Generator, plant: g.Satellite, dyn: g.DynamicsConfig, state: g.State
    ) -> tuple[g.Satellite, g.DynamicsConfig, g.State]:
        plant.adcs.reaction_wheels[0].max_torque = next(draws)
        return plant, dyn, state

    state = g.State(
        g.AttitudeState(START, np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 6800.0, 3100.0], EPOCH_JD),
        g.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    ensemble = g.simulate_mc(
        design,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        g.MCConfig(custom=change_wheel),
        n_runs=len(limits),
        max_workers=2,
        backend=backend,
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True, reaction_wheel_torque=True),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    assert not ensemble.failures
    assert design.adcs.reaction_wheels[0].max_torque == 5e-3
    for sat, cap in zip(ensemble.satellite(), limits, strict=True):
        assert sat.fields["commanded_wheel_torque"][0, 0] == pytest.approx(_request(DESIGN))
        assert sat.fields["reaction_wheel_torque"][0, 0] == pytest.approx(cap)


@pytest.mark.parametrize(("backend", "package"), [("C", "cpp"), ("Rust", "rust")])
def test_custom_draw_preserves_native_wheels(backend: str, package: str) -> None:
    from importlib import import_module

    wheel = import_module(f"GenADCS.backends.{package}.hardware").ReactionWheel
    design = _design()
    design.adcs.reaction_wheels = [
        wheel((0.0, 0.0, 0.0), tuple(axis), ROTOR, max_torque=5e-3, max_momentum=5e-2)
        for axis in np.eye(3)
    ]

    def reduce_limit(
        _rng: np.random.Generator, plant: g.Satellite, dyn: g.DynamicsConfig, state: g.State
    ) -> tuple[g.Satellite, g.DynamicsConfig, g.State]:
        motor = plant.adcs.reaction_wheels[0]
        assert type(motor) is wheel
        motor.max_torque = LIMIT
        return plant, dyn, state

    members = _run(backend, [design, design], g.MCConfig(custom=reduce_limit))
    assert design.adcs.reaction_wheels[0].max_torque == 5e-3
    for fields in members.values():
        assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(_request(DESIGN))
        assert fields["reaction_wheel_torque"][0, 0] == pytest.approx(LIMIT)


def test_python_workers_only_receive_the_model_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model's unused Python controller cannot be sent to a spawned process."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    monkeypatch.setattr(
        "GenADCS.backends.shared.montecarlo.ProcessPoolExecutor",
        partial(ProcessPoolExecutor, mp_context=get_context("spawn")),
    )

    def unused(*args: Any) -> None:
        raise AssertionError("Model callbacks do not run")

    model = _design(inertia=0.06)
    model.adcs.state_machine = None
    model.adcs.controller = g.CustomController.from_python(unused)
    state = g.State(
        g.AttitudeState(START, np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 6800.0, 3100.0], EPOCH_JD),
        g.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    result = g.simulate_mc(
        _design(),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        g.MCConfig(inertia=lambda _: DRAW * np.eye(3)),
        model_satellite=model,
        n_runs=2,
        max_workers=2,
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    assert not result.failures
    assert len(result.runs) == 2
    for sat in result.satellite():
        assert sat.fields["commanded_wheel_torque"][0, 0] == pytest.approx(_request(0.06))


@pytest.mark.parametrize("package", ["cpp", "rust"])
@pytest.mark.parametrize("per_mode", [False, True])
def test_custom_draw_keeps_python_callback_with_native_gyro(package: str, per_mode: bool) -> None:
    from importlib import import_module

    sensors = import_module(f"GenADCS.backends.{package}.hardware.ADCS_subsystem.sensors")
    design = _design()
    design.adcs.sensors = [
        sensors.Gyroscope(np.zeros(3), UNIT, UNIT, 10.0, 1e-8 * np.eye(3), np.zeros(3))
    ]

    def command(inputs: Any, _state: Any, torque: Any, _dipole: Any) -> None:
        torque[0] = inputs.params[0]

    def estimate(_inputs: Any, _state: Any, _q: Any, rate: Any, _cov: Any) -> None:
        rate[1] = 0.0123

    controller = g.CustomController.from_python(command, params=[LIMIT])
    design.adcs.estimator = g.CustomEstimator.from_python(
        estimate, START, np.zeros(3), 1e-4 * np.eye(6)
    )
    if per_mode:
        mode = ADCSMode("point", goal=g.QuaternionGoal(UNIT), controller=controller)
        design.adcs.state_machine = ADCSStateMachine("point", [mode])
    else:
        design.adcs.state_machine = None
        design.adcs.controller = controller

    def draw(
        _rng: np.random.Generator, plant: g.Satellite, dyn: g.DynamicsConfig, state: g.State
    ) -> tuple[g.Satellite, g.DynamicsConfig, g.State]:
        assert type(plant.adcs.sensors[0]) is sensors.Gyroscope
        machine = plant.adcs.state_machine
        law = machine.modes[0].controller if machine else plant.adcs.controller
        assert isinstance(law, g.CustomController)
        law.params[0] *= 2
        return plant, dyn, state

    fields = _run("Python", design, g.MCConfig(custom=draw))["sat_000"]
    assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(2 * LIMIT)
    assert fields["estimated_rate"][0, 1] == pytest.approx(0.0123)
    assert controller.params[0] == LIMIT
