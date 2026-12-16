"""Public input errors must be caught before propagation or sampling."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.shared.validation import validate_simulation_config

from .conftest import ZERO, geometry


@pytest.mark.parametrize("kind", [
    "AttitudeMEKF", "AttitudeEKF", "AttitudeBatchedUKF", "AttitudeSequentialUKF",
    "AttitudeSequentialSRUKF", "AugmentedAttitudeMEKF", "AugmentedAttitudeUKF",
    "AugmentedAttitudeSRUKF",
])
def test_zero_initial_filter_quaternion(api, kind) -> None:
    module = import_module(f"GenADCS.backends.{api.name}.hardware.ADCS_subsystem.estimator.attitude_estimator")
    estimator = getattr(module, kind)
    covariance = np.eye(7 if kind == "AttitudeEKF" else 6)
    with pytest.raises(ValueError, match="quaternion"):
        estimator(np.zeros(4), ZERO, covariance, 1e-6)


@pytest.mark.parametrize("bad", [0.0, np.inf, np.nan])
def test_initial_quaternion_changed_after_construction(api, bad) -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import AttitudeMEKF
    from GenADCS.backends.python.hardware import ADCSSubsystem, Satellite, SatelliteGeometry

    estimator = AttitudeMEKF(np.array([1., 0., 0., 0.]), ZERO, np.eye(6), 1e-6)
    sat = Satellite(geometry=SatelliteGeometry(1.0, np.eye(3)), adcs=ADCSSubsystem(estimator=estimator))
    estimator.quaternion[:] = [bad, 0., 0., 0.]
    with pytest.raises(ValueError, match="quaternion"):
        validate_simulation_config(sat, api.backend)


def test_reject_ignored_thruster_noise_but_keep_specific_impulse(api) -> None:
    def satellite(noise):
        thruster = api.hardware.Thruster(ZERO, [1., 0., 0.], 1.0, 215.0, noise=noise)
        return api.hardware.Satellite(
            geometry=geometry(api), adcs=api.hardware.ADCSSubsystem(thrusters=[thruster]),
        )

    quiet = satellite(0.0)
    validate_simulation_config(quiet, api.backend)
    assert quiet.adcs.thrusters[0].isp == 215.0
    with pytest.raises(NotImplementedError, match=r"Thruster\[0\].*noise"):
        validate_simulation_config(satellite(1e-3), api.backend)
