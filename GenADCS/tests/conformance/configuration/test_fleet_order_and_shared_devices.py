"""Satellite order past sat_999, and a device object listed twice in one satellite."""

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult

from .conftest import IDENTITY, ZERO, assert_identical, load_backend, random_walk_gyro_run

FLEET = 1001  # sat_000 ... sat_1000: "sat_1000" < "sat_101" as text


def _zero_duration_fleet(api):
    hw, st = api.hardware, api.state
    satellites = [hw.Satellite(hw.SatelliteGeometry(float(i + 1), np.diag([0.11, 0.10, 0.08])),
                               adcs=hw.ADCSSubsystem()) for i in range(FLEET)]
    states = [st.State(st.AttitudeState(IDENTITY, ZERO),
                       st.OrbitalState.from_cartesian([6_878_137.0 + i, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461192.5))
              for i in range(FLEET)]
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.25), tf=0.0, progress=False)
    return api.simulate_constellation(
        satellites, api.env.Environment(), api.config.DynamicsConfig(forces=[], torques=[]), states, solver,
        backend=api.backend, resultsformat=api.ResultsFormat(N=1, satellite_position=True))


def test_fleet_past_sat_999_keeps_hardware_and_states_paired(api, tmp_path):
    result = _zero_duration_fleet(api)
    loaded = SimulationResult.load(result.save(tmp_path / "fleet.h5"))
    expected_keys = [f"sat_{i:03d}" for i in range(FLEET)]
    assert list(result.satellites) == expected_keys
    assert list(loaded.satellites) == expected_keys
    for key, sat in loaded.satellites.items():
        # Satellite i was placed i metres further out and has mass i + 1.
        i = int(key[4:])
        assert sat.fields["satellite_position"][0, 0] == 6_878_137.0 + i
        assert sat.satellite_config["geometry"]["mass"] == float(i + 1)
    arguments = loaded.to_inputs()
    masses = np.array([satellite.geometry.mass for satellite in arguments["satellites"]])
    offsets = np.array([state.orbit.position[0] for state in arguments["states"]]) - 6_878_137.0
    np.testing.assert_array_equal(masses, np.arange(1, FLEET + 1, dtype=float))
    np.testing.assert_array_equal(offsets, np.arange(FLEET, dtype=float))


STEP = 0.25


def _one_step_fleet(api):
    """1,001 copies of one satellite, member i spinning at (i + 1) mrad/s about its z axis."""
    hw, st = api.hardware, api.state
    satellite = hw.Satellite(hw.SatelliteGeometry(4.0, np.diag([0.11, 0.10, 0.08])), adcs=hw.ADCSSubsystem())
    states = [st.State(st.AttitudeState(IDENTITY, np.array([0.0, 0.0, 1e-3 * (i + 1)])),
                       st.OrbitalState.from_cartesian([6_878_137.0 + i, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461192.5))
              for i in range(FLEET)]
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(STEP), tf=STEP, progress=False)
    fmt = api.ResultsFormat(N=1, satellite_attitude=True, satellite_rate=True, satellite_position=True,
                            satellite_velocity=True)
    return api.simulate_constellation(
        satellite, api.env.Environment(), api.config.DynamicsConfig(forces=[], torques=[]), states, solver,
        backend=api.backend, resultsformat=fmt)


def test_fleet_past_sat_999_takes_a_step(api):
    # A torque-free spin about a principal axis keeps its rate and turns the
    # attitude by w t about that axis: q = [cos(w t / 2), 0, 0, -sin(w t / 2)]
    # in the frame convention of test_analytical_simulations (rotvec -w t).
    # One RK4 step of the linear quaternion equation is the fourth-order
    # Taylor polynomial of that rotation: it is off by about (w t / 2)^5 / 120.
    result = _one_step_fleet(api)
    assert list(result.satellites) == [f"sat_{i:03d}" for i in range(FLEET)]
    for i, sat in enumerate(result.satellites.values()):
        rate = 1e-3 * (i + 1)
        np.testing.assert_array_equal(sat.fields["satellite_rate"], [[0.0, 0.0, rate]] * 2)
        angle = 0.5 * rate * STEP
        np.testing.assert_allclose(sat.fields["satellite_attitude"][1], [np.cos(angle), 0.0, 0.0, -np.sin(angle)],
                                   rtol=0, atol=angle**5 / 60.0 + 1e-15)
        assert sat.fields["satellite_position"][0, 0] == 6_878_137.0 + i


def test_fleet_past_sat_999_agrees_across_backends():
    results = {}
    for name in ("python", "cpp", "rust"):
        try:
            api = load_backend(name)
        except ImportError as exc:
            pytest.fail(f"{name} backend is unavailable; build its extension first: {exc}")
        results[name] = _one_step_fleet(api)
    for key, sat in results["python"].satellites.items():
        for other in ("cpp", "rust"):
            fields = results[other].satellites[key].fields
            for name, atol in (("satellite_attitude", 1e-15), ("satellite_rate", 0.0),
                               ("satellite_position", 1e-8), ("satellite_velocity", 1e-11)):
                np.testing.assert_allclose(sat.fields[name], fields[name], rtol=0, atol=atol,
                                           err_msg=f"{other} {key} {name}")


def _satellite_result():
    return SatelliteResult(np.zeros(1), {}, {})


def test_results_order_keys_by_number():
    result = SimulationResult(2461000.5, 1, "Python", {"sat_1000": _satellite_result(), "sat_999": _satellite_result()})
    assert list(result.satellites) == ["sat_999", "sat_1000"]
    runs = MonteCarloResult({"run_1000": result, "run_999": result})
    assert list(runs.runs) == ["run_999", "run_1000"]
    with pytest.raises(ValueError, match="same number"):
        SimulationResult(2461000.5, 1, "Python", {"sat_001": _satellite_result(), "sat_0001": _satellite_result()})


# --------------------------------------------------------------------------
# One gyro object listed twice
# --------------------------------------------------------------------------

def _shared_gyro_run(api, where):
    """A gyro appended twice and switched on by a mode, an OBC mode or a telecommand.

    Python names the gyro by the object; the C++ and Rust masks take class names.
    """
    hw = api.hardware
    sat, env, dynamics, state, solver, fmt = random_walk_gyro_run(api)
    gyro = sat.adcs.sensors[0]
    sat.adcs.sensors = [gyro, gyro]
    key = gyro if api.name == "python" else "Gyroscope"
    mask = {"*": False, key: True}
    if where == "mode":
        sat.adcs.state_machine = hw.ADCSStateMachine(initial="on", modes=[hw.ADCSMode("on", sensors=mask)])
    else:
        gyro.enabled = False  # until the OBC switches it on
        sat.adcs.state_machine = hw.ADCSStateMachine(initial="off", modes=[hw.ADCSMode("off")])
        if where == "obc":
            modes = [hw.Mode("on", bindings={"adcs": "off", "sensors": mask})]
            transitions, timeline = [], []
        else:
            modes = [hw.Mode("idle", bindings={"adcs": "off"}), hw.Mode("on", bindings={"adcs": "off"})]
            transitions = [hw.Transition("idle", "on", hw.Telecommand("go", sensors=mask))]
            timeline = [(0.5, "go")]
        sat.obc = hw.OBCSubsystem(
            state_machine=hw.OBCStateMachine(initial=modes[0].name, modes=modes, transitions=transitions),
            N=1, timeline=timeline)
    return api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=fmt, seed=11)


@pytest.mark.parametrize("where", ["mode", "obc", "telecommand"])
def test_device_listed_twice_stays_one_object(api, where, tmp_path):
    result = _shared_gyro_run(api, where)
    readings = result.satellites["sat_000"].fields["gyroscope_reading"]
    if where == "telecommand":
        assert not np.isfinite(readings[0]).any()  # off until the telecommand at 0.5 s
    # The mask switches on the gyro object, which is both places: six channels.
    assert np.isfinite(readings[-1]).all()
    assert result.rerunnable, result.configuration.get("reason")
    loaded = SimulationResult.load(result.save(tmp_path / "shared.h5"))
    satellite = loaded.satellites["sat_000"].to_satellite()
    assert satellite.adcs.sensors[0] is satellite.adcs.sensors[1]
    assert_identical(result, loaded.rerun())
