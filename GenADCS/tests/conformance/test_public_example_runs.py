"""Bounded runs of the hardware and plotting examples on the integration job.

Run the real setups, solvers and plots for a few records. This checks startup
and plotted data, not long-run accuracy, graphical appearance or the Godot UI.
The augmented, thruster, QUEST and Hohmann examples have dedicated tests.
"""

import sys
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

import GenADCS

_ADCS = "hardware.ADCS_subsystem"
_BACKENDS = {"Python": "python", "C": "cpp", "Rust": "rust"}
_CONTROLLERS = (
    "4rw_linf_desat",
    "bcross",
    "bdot",
    "lovera",
    "magspin",
    "mode_switching_attitude",
    "mrp_l2_nadir",
    "wisniewski",
    "wisniewski_pd",
)
_CASES = [
    *(f"{_ADCS}.controllers.example_{name}" for name in _CONTROLLERS),
    *(
        f"{_ADCS}.estimator.example_{prefix}{name}"
        for prefix in ("", "cubesat_")
        for name in ("ekf", "mekf", "ukf", "bukf", "srukf")
    ),
    "hardware.OBC_subsystem.example_obc_state_machine",
    "hardware.OBC_subsystem.example_obc_godot",
    "plotting.atmosphere.aerodynamic_force",
    "plotting.atmosphere.aerodynamic_torque",
    "plotting.atmosphere.atmospheric_density",
    "plotting.atmosphere.relative_atmospheric_velocity",
    "plotting.attitude.euler_angles",
    "plotting.attitude.mrp",
    "plotting.attitude.quaternion",
    "plotting.attitude.quaternion_components",
    "plotting.attitude.rodrigues",
    "plotting.attitude.torque",
    "plotting.cpp_dop853_full",
    "plotting.ephemeris.earth_vector",
    "plotting.ephemeris.eclipse_state",
    "plotting.ephemeris.gravity_gradient_torque",
    "plotting.ephemeris.j_force",
    "plotting.ephemeris.lunisolar_force",
    "plotting.ephemeris.srp_force",
    "plotting.ephemeris.srp_torque",
    "plotting.ephemeris.sun_vector",
    "plotting.estimators.absolute_knowledge_error_quaternion",
    "plotting.estimators.absolute_knowledge_error_rate",
    "plotting.estimators.estimated_attitude",
    "plotting.estimators.estimated_attitude_covariance",
    "plotting.estimators.estimated_rate",
    "plotting.estimators.estimated_rate_covariance",
    "plotting.estimators.flagship_leo_all_sensors",
    "plotting.estimators.kalman_gain",
    "plotting.estimators.measurement_innovation",
    "plotting.estimators.measurement_innovation_covariance",
    "plotting.estimators.measurement_residual",
    "plotting.estimators.normalized_estimation_error_squared",
    "plotting.estimators.normalized_innovation_squared",
    "plotting.magnetic_field.magnetic_field",
    "plotting.magnetic_field.magnetic_field_magnitude",
    "plotting.magnetic_field.magnetic_torque",
    "plotting.position.J2",
    "plotting.position.altitude",
    "plotting.position.force",
    "plotting.position.latitude_longitude",
    "plotting.position.position",
    "plotting.position.velocity",
    "plotting.rate.angular_magnitude",
    "plotting.rate.body_angular_rate",
    "plotting.rate.inertial_angular_rate",
    "plotting.rust_dop853_full",
    "plotting.sensors.accelerometer",
    "plotting.sensors.coarse_sun_sensor",
    "plotting.sensors.fine_earth_sensor",
    "plotting.sensors.fine_sun_sensor",
    "plotting.sensors.flagship_leo_all_sensors",
    "plotting.sensors.gnss",
    "plotting.sensors.gyroscope",
    "plotting.sensors.magnetometer",
    "plotting.sensors.star_tracker",
]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", _CASES)
def test_public_example(
    name: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    example = import_module(f"GenADCS.examples.other.{name}")
    if hasattr(example, "backend"):
        monkeypatch.setattr(example, "backend", _BACKENDS[backend])
    if hasattr(example, "BACKEND"):
        monkeypatch.setattr(example, "BACKEND", backend)
    if hasattr(example, "viewer"):
        monkeypatch.setattr(example, "viewer", lambda *args, **kwargs: None)

    simulate = GenADCS.simulate
    runs = []
    # Run the complete 20 s star tracker demo to exercise the Earth exclusion cone.
    intervals = 80 if name == "plotting.sensors.star_tracker" else 4

    def short_run(satellite, environment, dynamics, state, solver, **kwargs):
        if hasattr(example, "backend") or hasattr(example, "BACKEND"):
            assert kwargs["backend"] == backend
        else:
            # Several controllers use a literal backend in the call.
            assert kwargs["backend"] == "Python"
            kwargs["backend"] = backend
        dt = (
            solver.dt
            if isinstance(solver, GenADCS.CoupledSolver)
            else solver.attitude.dt
        )
        # The long DOP853 demos normally record just one step in 1000.
        stride = min(kwargs["resultsformat"].N, 4)
        kwargs["resultsformat"] = replace(kwargs["resultsformat"], N=stride)
        solver = replace(solver, tf=intervals * stride * dt, progress=False)
        result = simulate(satellite, environment, dynamics, state, solver, **kwargs)
        runs.append(result)
        return result

    # Estimator scripts import simulate inside run_example.
    monkeypatch.setattr(
        example if hasattr(example, "simulate") else GenADCS, "simulate", short_run
    )
    try:
        if name.startswith("hardware.") and ".estimator." not in name:
            example.main(show=False)
        else:
            example.main()
        (run,) = runs
        assert run.backend == backend
        rows = run.satellites["sat_000"]
        assert len(rows.times_s) == intervals + 1
        assert rows.times_s[0] == 0
        assert np.all(np.diff(rows.times_s) > 0)
        for q in (rows.satellite_attitude, rows.estimated_attitude):
            if q is not None:
                np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-9)
        if name == "plotting.sensors.star_tracker":
            readings = rows.autonomous_star_tracker_reading
            assert np.isfinite(readings[0]).all()
            assert np.isnan(readings[-1]).all()
        assert plt.get_fignums()
        for number in plt.get_fignums():
            assert any(ax.has_data() for ax in plt.figure(number).axes)
    finally:
        plt.close("all")


def test_python_controller_example(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    example = import_module(
        f"GenADCS.examples.other.{_ADCS}.controllers.example_custom_controller"
    )
    times, commands = [], []
    damp_spin = example.damp_spin

    def record(inputs, state, wheel_torque, magnetic_dipole):
        damp_spin(inputs, state, wheel_torque, magnetic_dipole)
        times.append(inputs.time_s)
        commands.append(wheel_torque[0])

    monkeypatch.setattr(example, "damp_spin", record)
    example.main()
    # N=2 at dt=0.05 s including both endpoints, gain 0.05 on 0.1 rad/s.
    np.testing.assert_allclose(times, np.arange(81) * 0.1)
    assert commands[0] == pytest.approx(-0.005)
    assert abs(commands[-1]) < abs(commands[0])
