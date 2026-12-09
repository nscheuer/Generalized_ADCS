"""Environment.to_json/from_json across the C++ (pybind11) and Rust (Python class) boundaries."""

from __future__ import annotations

import json
from importlib import import_module

import pytest

NATIVE = {"cpp": "C", "rust": "Rust"}


@pytest.mark.parametrize("name", tuple(NATIVE))
def test_native_environment_json_methods(name) -> None:
    env_module = import_module(f"GenADCS.backends.{name}.environment")
    gravity = import_module(f"GenADCS.backends.{name}.environment.gravity")
    environment = env_module.Environment(atmosphere=env_module.NRLMSISE00(), magnetic_field=env_module.WMM(),
                                         j_gravity=gravity.J4(), ephemeris=env_module.DE421())
    text = environment.to_json()
    assert isinstance(text, str)
    document = json.loads(text)
    assert (document["schema"], document["version"]) == ("GenADCS.Environment", 1)
    assert document["magnetic_field"] == {"kind": "builtin", "name": "WMM", "config": {}}
    assert document["j_gravity"]["name"] == "J4" and document["j_gravity"]["config"]["degrees"] == [4]

    rebuilt = env_module.Environment.from_json(text)
    assert type(rebuilt) is env_module.Environment
    for role in ("atmosphere", "magnetic_field", "j_gravity", "ephemeris"):
        assert type(getattr(rebuilt, role)).__name__ == type(getattr(environment, role)).__name__
    assert rebuilt.to_json() == text
    # The keyword name is part of the binding contract on every backend.
    assert env_module.Environment.from_json(text=text, allow_custom=False).to_json() == text


def test_cpp_binding_docstrings_and_errors() -> None:
    env_module = import_module("GenADCS.backends.cpp.environment")
    assert "versioned JSON" in env_module.Environment.to_json.__doc__
    with pytest.raises(ValueError, match="not a GenADCS.Environment JSON document"):
        env_module.Environment.from_json(json.dumps({"schema": "GenADCS.RunConfig", "version": 1}))
    with pytest.raises(TypeError):
        env_module.Environment.from_json(text=None)


@pytest.mark.parametrize("source", ("python", "cpp", "rust"))
@pytest.mark.parametrize("target", tuple(NATIVE))
def test_environment_text_loads_on_every_backend(source, target) -> None:
    src = import_module(f"GenADCS.backends.{source}.environment")
    text = src.Environment(magnetic_field=src.CHAOS8(include_static=False)).to_json()
    rebuilt = import_module(f"GenADCS.backends.{target}.environment").Environment.from_json(text)
    assert type(rebuilt).__module__.startswith(f"GenADCS.backends.{target}.")
    assert rebuilt.magnetic_field.include_static is False
