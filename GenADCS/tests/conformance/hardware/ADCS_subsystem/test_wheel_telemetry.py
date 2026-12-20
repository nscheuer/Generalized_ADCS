"""Wheel encoders observe relative shaft speed. Onboard hardware converts to momentum."""

from pathlib import Path

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, Lovera, WisniewskiPD
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.base import (
    AttitudeEstimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
    WheelSaturationAbove,
    WheelSaturationMonitor,
)

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

DT = 0.25
Q = np.array([1.0, 0.0, 0.0, 0.0])
MEASURED = g.OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="measured")
SOLVERS = pytest.mark.parametrize("path", ["rk4", "split", "dop853"])
BACKENDS = pytest.mark.parametrize("backend", ["Python", "Rust", "C"])


def solver(path: str, tf: float) -> g.Solver | g.CoupledSolver:
    if path == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
            tf=tf,
            progress=False,
        )
    prop = g.CoupledDOP853Propagator(DT) if path == "dop853" else g.CoupledRK4Propagator(DT)
    return g.CoupledSolver(prop, tf=tf, progress=False)


def spacecraft(
    sensor: g.WheelSpeedSensor | None = None,
    rotor: float = 1e-5,
    every: int = 1,
    monitor: bool = False,
    fdir: bool = False,
    controller: bool = False,
    estimator: AttitudeEstimator | None = None,
) -> g.Satellite:
    wheels = [
        g.ReactionWheel((0, 0, 0), axis, rotor, 0.01, 0.002, speed_sensor=sensor)
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    ]
    machine = None
    if controller:
        point = ADCSMode(
            "point",
            goal=g.QuaternionGoal(Q),
            controller=g.AttitudeController(g.QuaternionPD(kp=0.0, kd=0.0)),
        )
        machine = ADCSStateMachine("point", [point])
    obc = None
    if monitor or fdir:
        obc = OBCSubsystem(
            state_machine=StateMachine(
                "wait",
                [Mode("wait"), Mode("dump")],
                transitions=[Transition("wait", "dump", WheelSaturationAbove(0.75))]
                if monitor
                else [],
            ),
            fdir=FDIR([WheelSaturationMonitor(0.75)], safe_mode="dump") if fdir else None,
        )
    return g.Satellite(
        g.SatelliteGeometry(4.0, 0.1 * np.eye(3)),
        adcs=g.ADCSSubsystem(
            reaction_wheels=wheels, N=every, estimator=estimator, state_machine=machine
        ),
        obc=obc,
    )


def initial(momentum: float = -0.001, rate: float = 0.0) -> g.State:
    return g.State(
        g.AttitudeState(Q, np.array([rate, 0.0, 0.0])),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
        g.WheelMomentumState(wheel_momentum=[0.0, 0.0, momentum]),
    )


def run(
    backend: str,
    path: str,
    sat: g.Satellite,
    *,
    model: g.Satellite | None = None,
    state: g.State | None = None,
    options: g.OnboardInputs = MEASURED,
    tf: float = 1.0,
    record: int = 1,
    seed: int = 21,
) -> g.SimulationResult:
    return g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        initial() if state is None else state,
        solver(path, tf),
        backend=backend,
        model_satellite=model,
        onboard_inputs=options,
        resultsformat=g.ResultsFormat(
            N=record,
            wheel_speed_reading=True,
            obc_mode=sat.obc is not None,
            commanded_wheel_torque=sat.adcs.state_machine is not None,
            estimated_rate=sat.adcs.estimator is not None,
        ),
        seed=seed,
    )


@BACKENDS
@SOLVERS
def test_measured_controller_uses_model_rotor_inertia(backend: str, path: str) -> None:
    # With a spherical body, zero gains and a spin about X, the entire
    # command is omega cross H. The Y torque is -omega_x * H_z.
    model = spacecraft(rotor=1e-5)
    for rotor, momentum in [(1.05e-5, -0.00105), (1.25e-5, -0.00125)]:
        sat = spacecraft(g.WheelSpeedSensor(), rotor, controller=True)
        result = run(backend, path, sat, model=model, state=initial(momentum, 0.1))
        fields = result.satellites["sat_000"].fields
        assert fields["wheel_speed_reading"][0, 2] == pytest.approx(-100)
        assert fields["commanded_wheel_torque"][0, 1] == pytest.approx(1e-4, abs=1e-14)
        assert fields["satellite_wheel_momenta"][0, 2] == momentum
        ideal = g.OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        result = run(backend, path, sat, model=model, state=initial(momentum, 0.1), options=ideal)
        assert result.satellites["sat_000"].fields["commanded_wheel_torque"][0, 1] == pytest.approx(
            -0.1 * momentum
        )


@BACKENDS
@SOLVERS
@pytest.mark.parametrize("fdir", [False, True])
def test_obc_waits_for_first_sample(backend: str, path: str, fdir: bool) -> None:
    # The wheel is halfway to its physical limit, but the onboard model
    # infers 100% from the same shaft speed. No transition before sampling.
    sat = spacecraft(g.WheelSpeedSensor(), monitor=not fdir, fdir=fdir)
    model = spacecraft(rotor=2e-5)
    inhibit = g.OnboardInputs(wheel_momentum="measured", on_missing="inhibit")
    for options in (MEASURED, inhibit):
        result = run(backend, path, sat, model=model, options=options)
        fields = result.satellites["sat_000"].fields
        np.testing.assert_array_equal(fields["obc_mode"][:, 0], [0, 1, 1, 1, 1])
        np.testing.assert_allclose(fields["satellite_wheel_momenta"][:, 2], -0.001)

    # The disabled encoder has now had a sampling opportunity. Strict mode
    # reports the missing reading at the next OBC decision, not at startup.
    off = spacecraft(g.WheelSpeedSensor(enabled=False), monitor=not fdir, fdir=fdir)
    with pytest.raises(ValueError, match="wheel") as error:
        run(backend, path, off)
    assert str(DT) in str(error.value)


@BACKENDS
@SOLVERS
def test_bias_walk_and_noise_reach_the_controller(backend: str, path: str) -> None:
    sensor = g.WheelSpeedSensor(bias=g.RandomWalkBias(0.5, initial_value=2.0), noise=0.25)
    sat = spacecraft(sensor, controller=True, every=2)
    result = run(backend, path, sat, state=initial(rate=0.1), tf=2.5)
    row = result.satellites["sat_000"]
    speed = row.fields["wheel_speed_reading"]
    # On a spherical spacecraft with identity wheel axes and zero PD gains,
    # the onboard command must follow the shared encoder draws at every tick.
    assert np.isnan(speed[1::2]).all()
    expected = np.cross(row.fields["satellite_rate"][::2], 1e-5 * speed[::2])
    np.testing.assert_allclose(
        row.fields["commanded_wheel_torque"][::2], expected, atol=2e-15, rtol=1e-11
    )
    assert np.linalg.norm(expected[0] - [0, 1e-4, 0]) > 1e-7


@BACKENDS
def test_encoder_walk_is_seeded_and_independent_of_white_noise_and_output(
    backend: str, tmp_path: Path
) -> None:
    # No motor drive. All speed changes in this experiment are measurement errors.
    def readings(walk: float, noise: float, record: int = 1) -> np.ndarray:
        sensor = g.WheelSpeedSensor(bias=g.RandomWalkBias(walk, initial_value=1.5), noise=noise)
        sat = spacecraft(sensor, every=2)
        result = run(backend, "rk4", sat, tf=8.0, record=record, seed=2**63 + 59)
        return result.satellites["sat_000"].fields["wheel_speed_reading"][::2]

    both = readings(0.5, 0.25)
    walk = readings(0.5, 0)
    noise = readings(0.0, 0.25)
    nominal = np.array([1.5, 1.5, -98.5])
    np.testing.assert_array_equal(walk[0], nominal)
    np.testing.assert_allclose(both, walk + (noise - nominal), atol=3e-14, rtol=0)
    np.testing.assert_array_equal(both[::3], readings(0.5, 0.25, record=3))
    assert np.all(np.std(np.diff(walk, axis=0), axis=0) > 0.0)
    assert not np.array_equal(walk[:, 0], walk[:, 1])

    sensor = g.WheelSpeedSensor(bias=g.RandomWalkBias(0.5, initial_value=1.5), noise=0.25)
    result = run(backend, "rk4", spacecraft(sensor, every=2), tf=8.0, seed=2**63 + 59)
    result.save(tmp_path / "wheel.h5")
    again = g.SimulationResult.load(tmp_path / "wheel.h5").rerun()
    np.testing.assert_array_equal(
        again.satellites["sat_000"].fields["wheel_speed_reading"][::2], both
    )


@BACKENDS
def test_encoder_independent_of_drive_and_signed_quantization(backend: str) -> None:
    sat = spacecraft(g.WheelSpeedSensor(bias=-0.25, resolution=0.5))
    sat.adcs.reaction_wheels[2].enabled = False
    result = run(backend, "rk4", sat, state=initial(-0.00064))
    row = result.satellites["sat_000"]
    np.testing.assert_allclose(row.fields["wheel_speed_reading"][:, 2], -64.5)
    np.testing.assert_allclose(row.fields["satellite_wheel_momenta"][:, 2], -0.00064)


@BACKENDS
@SOLVERS
def test_no_fallback_for_missing_or_disabled_sensor(backend: str, path: str) -> None:
    with pytest.raises(ValueError, match="WheelSpeedSensor"):
        run(backend, path, spacecraft())
    sat = spacecraft(g.WheelSpeedSensor(enabled=False), controller=True)
    with pytest.raises(ValueError, match="wheel"):
        run(backend, path, sat, state=initial(rate=0.1))
    recovery = g.OnboardInputs(
        attitude="ideal", angular_rate="ideal", wheel_momentum="measured", on_missing="inhibit"
    )
    row = run(backend, path, sat, state=initial(rate=0.1), options=recovery).satellites["sat_000"]
    assert np.isnan(row.fields["wheel_speed_reading"]).all()
    np.testing.assert_array_equal(row.fields["commanded_wheel_torque"], 0.0)


@BACKENDS
def test_fleet_selects_wheel_inputs_per_member(backend: str) -> None:
    sat = spacecraft(g.WheelSpeedSensor(bias=10.0), controller=True)
    state = initial(rate=0.1)
    result = g.simulate_constellation(
        [sat, sat],
        g.Environment(),
        g.DynamicsConfig(),
        [state, state],
        solver("rk4", 0.5),
        backend=backend,
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True),
        onboard_inputs=[
            MEASURED,
            g.OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"),
        ],
    )
    assert result.satellites["sat_000"].fields["commanded_wheel_torque"][0, 1] == pytest.approx(
        9e-5
    )
    assert result.satellites["sat_001"].fields["commanded_wheel_torque"][0, 1] == pytest.approx(
        1e-4
    )


@BACKENDS
def test_mc_encoder_streams_are_per_run_and_reproducible(backend: str) -> None:
    sensor = g.WheelSpeedSensor(bias=g.RandomWalkBias(0.3), noise=0.01)
    sat = spacecraft(sensor, controller=True)
    result = g.simulate_mc(
        sat,
        g.Environment(),
        g.DynamicsConfig(),
        initial(rate=0.1),
        solver("rk4", 0.5),
        g.MCConfig(),
        n_runs=2,
        backend=backend,
        max_workers=1,
        seed=711,
        resultsformat=g.ResultsFormat(wheel_speed_reading=True, commanded_wheel_torque=True),
        onboard_inputs=MEASURED,
    )
    speeds: list[np.ndarray] = []
    for run_index in range(2):
        row = result[run_index].satellites["sat_000"]
        speeds.append(row.fields["wheel_speed_reading"])
        np.testing.assert_allclose(
            row.fields["commanded_wheel_torque"],
            np.cross(row.fields["satellite_rate"], 1e-5 * row.fields["wheel_speed_reading"]),
            atol=1e-14,
        )
    assert not np.array_equal(speeds[0], speeds[1])


@BACKENDS
@SOLVERS
def test_rate_prediction_uses_the_measured_momentum(backend: str, path: str) -> None:
    # For orthogonal equal rotors with zero motor torque, the body-frame
    # vector K = h + J_rotor * omega stays fixed. A spherical bus rotates
    # omega about K with angular speed |K| / (J - J_rotor).
    rotor = 2e-5
    estimator = g.AttitudeMEKF(Q, np.array([0.1, 0.0, 0.0]), 1e-6 * np.eye(6), 1e-12)
    sat = spacecraft(g.WheelSpeedSensor(), estimator=estimator)
    result = run(backend, path, sat, model=spacecraft(rotor=rotor), state=initial(rate=0.1))
    rate = result.satellites["sat_000"].fields["estimated_rate"]
    kz = -100.0 * rotor
    k = np.hypot(kz, 0.1 * rotor)
    expected = 0.1 * kz / k * np.sin(k * DT / (0.1 - rotor))
    assert rate[1, 1] == pytest.approx(expected, abs=1e-12)


@BACKENDS
def test_inferred_impulse_requires_explicit_ideal_momentum(backend: str) -> None:
    estimator = g.AugmentedAttitudeMEKF(
        Q, np.zeros(3), 1e-6 * np.eye(9), 1e-12, estimate_external_torque=True
    )
    sat = spacecraft(g.WheelSpeedSensor(noise=0.01), estimator=estimator)
    with pytest.raises(ValueError, match="delivered impulse"):
        run(backend, "rk4", sat)


@BACKENDS
def test_round_after_applying_bias_and_scale(backend: str) -> None:
    # With separate operations 5 * 0.7 - 3 is exactly half a count.
    # A fused multiply-add would leave it just below the boundary.
    sensor = g.WheelSpeedSensor(bias=g.Bias(-3.0, scale_factor_error=-0.3), resolution=1.0)
    sat = spacecraft(sensor, controller=True)
    row = run(backend, "rk4", sat, state=initial(5.0e-5, 0.1)).satellites["sat_000"]
    assert row.fields["wheel_speed_reading"][0, 2] == 1.0
    assert row.fields["commanded_wheel_torque"][0, 1] == pytest.approx(-1e-6, abs=1e-15)


@BACKENDS
def test_bias_walk_scales_with_square_root_of_sample_interval(backend: str) -> None:
    # Holding the seed and sample index fixed, quadrupling the interval
    # doubles the accumulated walk. The first sample has no elapsed time.
    def offsets(every: int) -> np.ndarray:
        sensor = g.WheelSpeedSensor(bias=g.RandomWalkBias(0.5, initial_value=1.5))
        result = run(backend, "rk4", spacecraft(sensor, every=every), tf=every * 2.0)
        speed = result.satellites["sat_000"].fields["wheel_speed_reading"][::every]
        return speed - [1.5, 1.5, -98.5]

    short = offsets(1)
    assert np.linalg.norm(short[1]) > 0.0
    np.testing.assert_allclose(offsets(4), 2.0 * short, atol=3e-14, rtol=0.0)


@BACKENDS
@SOLVERS
def test_switching_estimators_reinterprets_the_same_reading(backend: str, path: str) -> None:
    filters = [
        g.AttitudeMEKF(Q, np.array([0.1, 0.0, 0.0]), 1e-6 * np.eye(6), 1e-12) for _ in range(2)
    ]
    sat = spacecraft(g.WheelSpeedSensor())
    sat.adcs.state_machine = ADCSStateMachine(
        "A",
        [ADCSMode("A", estimator=filters[0]), ADCSMode("B", estimator=filters[1])],
        timeline=[(2 * DT, "B")],
    )
    result = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        initial(),
        solver(path, 0.75),
        backend=backend,
        onboard_inputs=MEASURED,
        estimator_models=[
            (filters[0], spacecraft(rotor=2e-5)),
            (filters[1], spacecraft(rotor=3e-5)),
        ],
        resultsformat=g.ResultsFormat(
            estimated_rate=True, adcs_mode=True, wheel_speed_reading=True
        ),
    )
    fields = result.satellites["sat_000"].fields
    np.testing.assert_array_equal(fields["adcs_mode"][:, 0], [0, 0, 1, 1])
    np.testing.assert_allclose(fields["wheel_speed_reading"][:, 2], -100.0)
    # The real body is stationary. Apply the spherical-bus solution by
    # Rodrigues rotation to the onboard rate, using each mode's calibration.
    rate = np.array([0.1, 0.0, 0.0])
    for index, rotor in enumerate([2e-5, 3e-5, 3e-5], start=1):
        k = rotor * (rate + [0.0, 0.0, -100.0])
        axis = k / np.linalg.norm(k)
        angle = np.linalg.norm(k) * DT / (0.1 - rotor)
        rate = (
            rate * np.cos(angle)
            + np.cross(axis, rate) * np.sin(angle)
            + axis * np.dot(axis, rate) * (1.0 - np.cos(angle))
        )
        np.testing.assert_allclose(fields["estimated_rate"][index], rate, rtol=0, atol=1e-12)


@SOLVERS
def test_custom_controller_gets_the_selected_momentum(path: str) -> None:
    def control(
        inputs: g.ControllerInput,
        state: np.ndarray,
        wheel_torque: np.ndarray,
        magnetic_dipole: np.ndarray,
    ) -> None:
        wheel_torque[0] = inputs.wheel_momenta[2]

    sat = spacecraft(g.WheelSpeedSensor(bias=10.0))
    sat.adcs.controller = g.CustomController.from_python(control)
    result = g.simulate(
        sat,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        initial(),
        solver(path, 0.5),
        backend="Python",
        model_satellite=spacecraft(rotor=2e-5),
        onboard_inputs=MEASURED,
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True),
    )
    fields = result.satellites["sat_000"].fields
    assert fields["commanded_wheel_torque"][0, 0] == pytest.approx((-100 + 10) * 2e-5)


@BACKENDS
@SOLVERS
@pytest.mark.parametrize("controller", [Lovera, WisniewskiPD])
@pytest.mark.parametrize("compensate", [False, True])
def test_magnetic_pointing_needs_encoder_only_for_compensation(
    backend: str, path: str, controller: type, compensate: bool
) -> None:
    """A disabled encoder cannot invalidate an independent pointing reference."""
    sensor = g.WheelSpeedSensor(enabled=False)
    mode = ADCSMode(
        "track",
        goal=g.QuaternionGoal(Q),
        controller=controller(1e-5, 1e-5, gyro_compensation=compensate),
    )
    zero = np.zeros(3)
    sat = g.Satellite(
        g.SatelliteGeometry(4.0, 0.1 * np.eye(3)),
        adcs=g.ADCSSubsystem(
            reaction_wheels=spacecraft(sensor).adcs.reaction_wheels,
            magnetorquers=[g.Magnetorquer((0.0, 0.0, 0.0), tuple(a), 1.0) for a in np.eye(3)],
            sensors=[Magnetometer(zero, Q, Q, 1.0, 1e-16 * np.eye(3), zero)],
            state_machine=ADCSStateMachine("track", [mode]),
        ),
    )

    def simulate(options: g.OnboardInputs) -> g.SimulationResult:
        return g.simulate(
            sat,
            g.Environment(magnetic_field=g.IGRF14()),
            g.DynamicsConfig(forces=[], torques=[]),
            initial(rate=0.01),
            solver(path, DT),
            backend=backend,
            onboard_inputs=options,
            resultsformat=g.ResultsFormat(commanded_magnetic_dipole=True, wheel_speed_reading=True),
        )

    if compensate:
        with pytest.raises(ValueError, match="wheel_momentum"):
            simulate(MEASURED)
        options = g.OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="measured", on_missing="inhibit"
        )
    else:
        options = MEASURED
    fields = simulate(options).satellites["sat_000"].fields
    assert np.isnan(fields["wheel_speed_reading"][0]).all()
    if compensate:
        np.testing.assert_array_equal(fields["commanded_magnetic_dipole"], 0.0)
    else:
        assert np.linalg.norm(fields["commanded_magnetic_dipole"][0]) > 0.0
