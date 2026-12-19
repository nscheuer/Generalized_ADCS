"""Native Kalman filters must keep their measurement policy on copy and replay."""

from copy import deepcopy
from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult.configuration import satellite_codec

FILTERS = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
    "AugmentedAttitudeMEKF",
    "AugmentedAttitudeUKF",
    "AugmentedAttitudeSRUKF",
)


def _filter(api: Any, name: str, **settings: Any) -> Any:
    covariance = np.eye(7 if name == "AttitudeEKF" else 6)
    return getattr(api, name)(
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), covariance, 1e-8, **settings
    )


@pytest.mark.parametrize("name", FILTERS)
def test_saturation_settings(subsystem_backend: Any, name: str) -> None:
    default = _filter(subsystem_backend, name)
    assert default.saturation_policy == "discard"
    assert default.saturation_inflation is None
    for policy in ("censored", "as_reported"):
        estimator = _filter(subsystem_backend, name, saturation_policy=policy)
        assert estimator.saturation_policy == policy
        assert estimator.saturation_inflation is None

    for policy in ("discard", "censored"):
        with pytest.raises(ValueError, match="saturation_inflation"):
            _filter(subsystem_backend, name, saturation_policy=policy, saturation_inflation=2.0)
    for factor in (None, -1.0, 0.0, 1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="saturation_inflation"):
            _filter(
                subsystem_backend, name, saturation_policy="inflate", saturation_inflation=factor
            )


@pytest.mark.parametrize("name", ("AttitudeEstimator", *FILTERS))
def test_native_saturation_help(subsystem_backend: Any, name: str) -> None:
    help_text = getattr(subsystem_backend, name).__doc__ or ""
    for keyword in (
        "saturation_policy",
        "saturation_inflation",
        "discard",
        "as_reported",
        "censored",
        "inflate",
        "greater than one",
    ):
        assert keyword in help_text


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
@pytest.mark.parametrize("name", FILTERS)
def test_unknown_policy_lists_alternatives(backend: str, name: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    with pytest.raises(ValueError) as error:
        _filter(api, name, saturation_policy="unknown")
    assert str(error.value) == (
        "saturation_policy must be one of ('as_reported', 'discard', 'censored', 'inflate')"
    )


@pytest.mark.parametrize("name", FILTERS)
def test_saturation_replay(subsystem_backend_name: str, name: str) -> None:
    hardware = import_module(f"GenADCS.backends.{subsystem_backend_name}.hardware")
    estimator = _filter(
        hardware.ADCS_subsystem, name, saturation_policy="inflate", saturation_inflation=17.0
    )
    if subsystem_backend_name == "cpp":
        copied = deepcopy(estimator)
        assert copied.saturation_policy == "inflate"
        assert copied.saturation_inflation == 17.0

    geometry = hardware.SatelliteGeometry(1.0, np.eye(3), [], np.zeros(3))
    adcs = hardware.ADCSSubsystem([], [], estimator=estimator)
    block = satellite_codec.encode_satellite(hardware.Satellite(geometry, adcs))
    restored = satellite_codec.decode_satellite(block).adcs.estimator
    assert restored.saturation_policy == "inflate"
    assert restored.saturation_inflation == 17.0

    # An existing run without a saved policy used the reported value, even at a rail.
    config = block["estimator"]["config"]
    del config["saturation_policy"], config["saturation_inflation"]
    legacy = satellite_codec.decode_satellite(block).adcs.estimator
    assert legacy.saturation_policy == "as_reported"
    assert legacy.saturation_inflation is None
