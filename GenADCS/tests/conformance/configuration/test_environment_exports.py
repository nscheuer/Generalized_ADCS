"""The environment namespace exposes the same model types as its submodules."""

import pytest

from .conftest import module_of


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("gravity", "J2"),
        ("gravity", "J3"),
        ("gravity", "J4"),
        ("gravity", "J5"),
        ("gravity", "J6"),
        ("gravity", "JGravityModel"),
        ("atmosphere", "AtmosphericModel"),
        ("ephemeris", "EphemerisModel"),
    ],
)
def test_environment_exposes_model_type(api, module, name):
    source = module_of(api, f"environment.{module}")
    assert getattr(api.env, name) is getattr(source, name)
