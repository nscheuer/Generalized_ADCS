"""Rust bindings must take the Python backend's argument names as keywords.

The cases of test_cpp_keyword_calls.py are run on the Rust extension that holds
the same binding. The cases below them are bindings that the C++ list lacks.
"""

from __future__ import annotations

import inspect
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import GenADCS.backends
from GenADCS.tests.bindings import test_cpp_keyword_calls as cases
from GenADCS.tests.bindings.test_cpp_keyword_calls import DCM_A, NOISE, Call, Q, R, V

RUST = Path(GenADCS.backends.__file__).parent / "rust"
SUBSYSTEM = "hardware.ADCS_subsystem._subsystem"
FRAMES = "helpers.math.frames._frames"

# The Rust extensions that hold the bindings of one C++ extension.
EXTENSIONS: dict[str, tuple[str, ...]] = {
    "_state": ("state._state",),
    cases.ENVIRONMENT: (
        "environment.atmosphere._atmosphere",
        "environment.ephemeris._ephemeris",
        "environment.gravity._gravity",
        "environment.magnetic_field_model._magnetic_field_model",
    ),
    cases.SUBSYSTEM: (SUBSYSTEM, "helpers.random._random"),
    cases.ESTIMATOR: (SUBSYSTEM,),
}


class Joined:
    """Look a name up in each of several modules."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.modules = [import_module(f"GenADCS.backends.rust.{name}") for name in names]

    def __getattr__(self, name: str) -> Any:
        for module in self.modules:
            if hasattr(module, name):
                return getattr(module, name)
        raise AttributeError(name)


def rust(module: str) -> Any:
    """Return the Rust counterpart of a C++ extension, or a Rust package by its own name."""
    return Joined(EXTENSIONS.get(module, (module,)))


def built(module: str) -> bool:
    for name in EXTENSIONS.get(module, (module,)):
        folder = RUST.joinpath(*name.split(".")[:-1])
        stem = name.rpartition(".")[2]
        if not any((folder / (stem + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
            return False
    return True


# C++ cases that the Rust bindings cannot run, with the reason.
NOT_IN_RUST = {
    "AtmosphericModel.density": "the Rust base class has a static method that only raises",
    "MagneticFieldModel.field": "the Rust base class is not a base of the models",
    "MagneticFieldModel.field_inertial_tesla": "the Rust base class is not a base of the models",
    "ADCSSubsystem.every_step": "C++ only",
    "Controller.validate_sensors": "the Rust base class has no methods",
    "_philox4x32": "named philox4x32 in Rust",
    "State": "C++ only",
    "sample": "C++ only",
    "sample_ekf": "C++ only",
    "sample_ukf": "C++ only",
    "sample_srukf": "C++ only",
    "sample_batched_ukf": "C++ only",
    "step": "the Rust function takes the sensor arrays and references of the Python backend",
    "ekf_step": "the Rust function takes the sensor arrays and references of the Python backend",
    "_RotationParameter.rotate": "the Rust classes do not derive from _RotationParameter",
    "_RotationParameter.inertial_to_body": "the Rust classes do not derive from _RotationParameter",
    "_RotationParameter.body_to_inertial": "the Rust classes do not derive from _RotationParameter",
}

PARAMETER_CLASSES = ("ModifiedRodriguesParameters", "RodriguesParameters")
CONTROLLERS = "hardware.ADCS_subsystem.controllers."

RUST_CALLS = [
    Call(
        "environment.atmosphere._atmosphere",
        "SMADAtmosphere.density",
        cases.POINT,
        "environment.atmosphere.SMAD.smad:SMADAtmosphere.density",
        lambda api: api.SMADAtmosphere(),
    ),
    Call(
        SUBSYSTEM,
        "NoController.validate_sensors",
        {"sensors": []},
        CONTROLLERS + "controller:NoController.validate_sensors",
        lambda api: api.NoController(),
    ),
    Call(
        "helpers.random._random",
        "philox4x32",
        {"seed": 11, "tick": 7, "sensor": 5, "block": 3},
        "helpers.random.philox:_philox4x32",
    ),
    *(
        Call(cases.HELPERS, f"{kind}.{name}", arguments, cases.PARAMETER + name, receiver)
        for kind in PARAMETER_CLASSES
        for receiver in (cases.rotation_receiver(kind, cases.MRP),)
        for name, arguments in (
            ("rotate", {"vector_i": V}),
            ("inertial_to_body", {"vector_i": V}),
            ("body_to_inertial", {"vector_b": V}),
        )
    ),
    *cases.same_name(
        FRAMES,
        "helpers.math.frames.frames",
        {
            "inertial_to_body_matrix": {"q_b_from_i": Q},
            "body_to_inertial_matrix": {"q_b_from_i": Q},
            "inertial_to_body": {"vector_i": V, "q_b_from_i": Q},
            "body_to_inertial": {"vector_b": V, "q_b_from_i": Q},
            "transform_vector": {"vector": V, "source_to_target_dcm": DCM_A},
            "transform_covariance": {"covariance_source": NOISE, "source_to_target_dcm": DCM_A},
        },
    ),
    Call(
        FRAMES,
        "gcrf_to_lvlh_matrix",
        {"position_gcrf": R, "velocity_gcrf": np.array([0.0, 7500.0, 0.0])},
        "helpers.math.frames.conversions:gcrf_to_lvlh_matrix",
    ),
    Call(
        "_simulate",
        "recorded_rows",
        {"times_s": np.arange(0.0, 5.0, 0.5), "dt": 0.5, "every": 2},
        "simulate:recorded_rows",
    ),
]

SHARED = [call for call in cases.CALLS if call.name not in NOT_IN_RUST]


@pytest.mark.parametrize("call", SHARED + RUST_CALLS, ids=lambda call: f"{call.module}.{call.name}")
def test_rust_keyword_call_matches_positional_call(
    call: Call, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not built(call.module):
        pytest.skip(f"the Rust extension for {call.module} is not built")
    # The shared cases build their arguments with this loader.
    monkeypatch.setattr(cases, "cpp", rust)
    cases.check(call, rust(call.module))


def test_cases_that_rust_cannot_run_are_cpp_cases() -> None:
    assert set(NOT_IN_RUST) <= {call.name for call in cases.CALLS}


@pytest.mark.parametrize(
    "method", ["field", "field_inertial_tesla", "field_and_rate_inertial_tesla"]
)
def test_rust_magnetic_base_class_names_its_arguments(method: str) -> None:
    """The base class only raises, so its argument names are read from the signature."""
    module = "environment.magnetic_field_model._magnetic_field_model"
    if not built(module):
        pytest.skip(f"the Rust extension {module} is not built")
    twin = f"environment.magnetic_field_model.magnetic_field_model:MagneticFieldModel.{method}"
    signature = inspect.signature(getattr(rust(module).MagneticFieldModel, method))
    assert [name for name in signature.parameters if name != "self"] == cases.python_names(twin)
