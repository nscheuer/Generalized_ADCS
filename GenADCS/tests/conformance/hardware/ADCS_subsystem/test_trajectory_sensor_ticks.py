"""Post-hoc sampling of a supplied trajectory on the two native backends."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS import DynamicsConfig, Environment, Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope


@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_sample_supplied_seconds_on_100_ms_ticks(backend: str) -> None:
    # The second row is 10 ps early. The last is exactly tick 10,485,762,
    # but dividing by 0.1 rounds the tick index down by nearly 2e-9.
    times = np.array([0.0, 0.3 - 1e-11, 0.3, 1_048_576.2])
    states = np.zeros((times.size, 13))
    states[:, 0] = 1.0
    states[:, 4:7] = (0.01, -0.02, 0.03)
    states[:, 7], states[:, 11] = 7_000_000.0, 7_500.0
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-12, np.zeros(3)
    )
    adcs = ADCSSubsystem(sensors=[gyro], N=1)
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)), adcs=adcs)
    environment = Environment()
    base = f"GenADCS.backends.{backend}.propagation.coupled_propagators"
    sample = import_module(f"{base}._coupled").sample_sensors
    prepare = import_module(f"{base}._coupled_dynamics")._prepare
    runtime = prepare(satellite, environment, DynamicsConfig(forces=[], torques=[]))
    if backend == "cpp":
        from GenADCS.backends.cpp.simulate import _as_cpp_adcs

        rows = sample(times, states, 2461000.5, 0.1, runtime, _as_cpp_adcs(adcs), 7)
    else:
        rows = sample(times, states, 2461000.5, 0.1, runtime, [gyro], environment, 7)
    clean = np.asarray(rows["gyroscope_clean"])
    np.testing.assert_array_equal(np.isfinite(clean[:, 0]), [True, False, True, True])
