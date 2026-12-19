"""Model satellites cross the C++ and Rust binding boundary.

``simulate(..., model_satellite=...)`` with each backend's own (native)
Satellite objects, and the native ``simulate_coupled`` entry points, which
take the model as its prepared hardware and its ADCS.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import OnboardInputs

INERTIA = np.diag([0.03, 0.04, 0.05])


@pytest.fixture(params=("cpp", "rust"))
def backend(request: pytest.FixtureRequest) -> SimpleNamespace:
    name = request.param
    return SimpleNamespace(
        name=name,
        config=import_module(f"GenADCS.backends.{name}.config"),
        environment=import_module(f"GenADCS.backends.{name}.environment"),
        hardware=import_module(f"GenADCS.backends.{name}.hardware"),
        goals=import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.goals"),
        propagation=import_module(f"GenADCS.backends.{name}.propagation"),
        solver=import_module(f"GenADCS.backends.{name}.solver"),
        state=import_module(f"GenADCS.backends.{name}.state"),
        simulate=import_module(f"GenADCS.backends.{name}.simulate"),
        dynamics=import_module(
            f"GenADCS.backends.{name}.propagation.coupled_propagators._coupled_dynamics"
        ),
    )


def _satellite(b: SimpleNamespace, inertia: np.ndarray, sensors: int = 1):
    hw = b.hardware
    wheels = [hw.ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-5, 5e-3, 5e-2) for a in np.eye(3)]
    zero, unit = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    sensors_mod = import_module(f"GenADCS.backends.{b.name}.hardware.ADCS_subsystem.sensors")
    gyros = [sensors_mod.Gyroscope(zero, unit, unit, 10.0, np.eye(3) * 1e-14, zero) for _ in range(sensors)]
    controller = hw.AttitudeController(
        feedback=hw.MRPFeedbackLinearized(kp=0.01, kd=0.14),
        feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(),
    )
    adcs = hw.ADCSSubsystem(
        reaction_wheels=wheels,
        sensors=gyros,
        N=1,
        state_machine=hw.ADCSStateMachine(
            initial="point",
            modes=[hw.ADCSMode("point", goal=b.goals.QuaternionGoal((1.0, 0.0, 0.0, 0.0)), controller=controller)],
        ),
    )
    return hw.Satellite(hw.SatelliteGeometry(4.0, inertia), adcs=adcs)


def _state(b: SimpleNamespace):
    st = b.state
    q0 = [np.cos(0.1), np.sin(0.1), 0.0, 0.0]
    return st.State(
        st.AttitudeState(q0, [0.0, 0.0, 0.0]),
        st.OrbitalState.from_cartesian([7_000_000.0, 0.0, 0.0], [0.0, 7_546.0, 0.0], 2461000.5),
        st.WheelMomentumState(wheel_momentum=[0.0, 0.0, 0.0]),
    )


def _simulate(b: SimpleNamespace, satellite, model):
    result = b.simulate.simulate(
        satellite,
        b.environment.Environment(),
        b.config.DynamicsConfig(forces=[], torques=[]),
        _state(b),
        b.solver.CoupledSolver(b.propagation.CoupledRK4Propagator(0.1), tf=1.0, progress=False),
        resultsformat=b.simulate.ResultsFormat(reference_torque=True),
        model_satellite=model,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    return result.satellites["sat_000"]


def test_native_satellites_take_a_native_model(backend: SimpleNamespace) -> None:
    truth = _satellite(backend, INERTIA)
    plain = _simulate(backend, truth, None)
    # Native satellites cannot be deep-copied: an equal one is built afresh.
    equal = _simulate(backend, truth, _satellite(backend, INERTIA))
    heavier = _simulate(backend, truth, _satellite(backend, 1.1 * INERTIA))
    assert np.array_equal(equal.satellite_attitude, plain.satellite_attitude)
    assert np.array_equal(equal.reference_torque, plain.reference_torque)
    # Rest to identity about x: tau_x = J_bus,xx nu_x, so the ratio is fixed.
    ratio = heavier.reference_torque[0, 0] / plain.reference_torque[0, 0]
    assert ratio == pytest.approx((1.1 * 0.03 - 1e-5) / (0.03 - 1e-5), rel=1e-12)


def test_native_model_must_list_the_same_devices(backend: SimpleNamespace) -> None:
    truth = _satellite(backend, INERTIA)
    with pytest.raises(ValueError, match="model_satellite has 2 sensors"):
        _simulate(backend, truth, _satellite(backend, INERTIA, sensors=2))


def test_native_entry_point_checks_the_model(backend: SimpleNamespace) -> None:
    """The compiled entry point itself rejects a model with other sensors."""
    truth = _satellite(backend, INERTIA)
    model = _satellite(backend, INERTIA, sensors=2)
    env = backend.environment.Environment()
    empty = SimpleNamespace(forces=(), torques=())
    runtime = backend.dynamics._prepare(truth, env, backend.config.DynamicsConfig(forces=[], torques=[]))
    model_runtime = backend.dynamics._prepare(model, env, empty)
    layout = import_module(
        f"GenADCS.backends.{backend.name}.propagation.coupled_propagators._state_layout"
    )
    if backend.name == "cpp":
        from GenADCS.backends.cpp.propagation._separate import simulate_coupled
        from GenADCS.backends.cpp.simulate import _as_cpp_adcs

        y0 = layout.pack_state(_state(backend), 3)
        with pytest.raises(ValueError, match="same sensors"):
            simulate_coupled(
                y0, 2461000.5, 0.1, 0.2, 1, runtime, _as_cpp_adcs(truth.adcs), 0, set(),
                False, 1e-9, np.array([1e-12]), 0.1, 1e-6, False, 500, None,
                model_runtime=model_runtime, model_adcs=_as_cpp_adcs(model.adcs),
            )
        with pytest.raises(ValueError, match="given together"):
            simulate_coupled(
                y0, 2461000.5, 0.1, 0.2, 1, runtime, _as_cpp_adcs(truth.adcs), 0, set(),
                False, 1e-9, np.array([1e-12]), 0.1, 1e-6, False, 500, None,
                model_runtime=model_runtime,
            )
    else:
        from GenADCS.backends.rust.propagation.coupled_propagators._coupled import (
            simulate_coupled,
        )

        y0 = layout.pack_state(_state(backend), 3)
        with pytest.raises(ValueError, match="same sensors"):
            simulate_coupled(
                y0, 2461000.5, 0.1, 0.2, 1, 1, runtime, truth.adcs.sensors, env,
                adcs=truth.adcs, model_runtime=model_runtime, model_adcs=model.adcs,
            )
        with pytest.raises(ValueError, match="given together"):
            simulate_coupled(
                y0, 2461000.5, 0.1, 0.2, 1, 1, runtime, truth.adcs.sensors, env,
                adcs=truth.adcs, model_runtime=model_runtime,
            )
