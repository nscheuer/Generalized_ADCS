"""Protect the keyword and help() contract on these pybind11 entry points."""

import re
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "hardware.ADCS_subsystem.sensors",
        "propagation._separate",
        "propagation.coupled_propagators._coupled",
    ],
)
def test_cpp_callable_help(module: str) -> None:
    api = import_module(f"GenADCS.backends.cpp.{module}")
    for name in getattr(api, "__all__", vars(api)):
        obj = getattr(api, name)
        if name.startswith("_") or not callable(obj):
            continue
        methods = vars(obj).items() if isinstance(obj, type) else [(name, obj)]
        for key, method in methods:
            if not callable(method) or (key.startswith("_") and key != "__init__"):
                continue
            signature, _, help_text = (method.__doc__ or "").partition("\n\n")
            assert help_text.strip(), f"{name}.{key} needs a help description"
            assert not re.search(r"\barg\d+:", signature), signature
