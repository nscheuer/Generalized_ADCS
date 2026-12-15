"""Satellite order past sat_999, and a device object listed twice in one satellite."""

import os

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult

from .conftest import IDENTITY, ZERO, assert_identical, random_walk_gyro_run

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
    if api.name == "python" and os.environ.get("NUMBA_DISABLE_JIT", "0") != "1":
        # The compiled Python constellation loop passes one state per satellite
        # in a tuple, and Numba refuses tuples of 1,000 or more, so a compiled
        # Python run cannot reach sat_1000. C++, Rust and uncompiled Python can.
        pytest.skip("compiled Python constellations are limited to 999 satellites (Numba tuple limit)")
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
