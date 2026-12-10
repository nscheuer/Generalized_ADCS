"""Python binding behavior for the native magnetorquer type."""

from typing import Any

import pytest


def test_magnetorquer_noise_and_bias_at_the_binding_boundary(subsystem_backend: Any) -> None:
    torquer = subsystem_backend.Magnetorquer(
        (1, 2, 3),
        (0, 0, 1),
        0.25,
        noise=0.02,
        bias=-0.01,
    )

    assert torquer.position == (1.0, 2.0, 3.0)
    assert torquer.orientation == (0.0, 0.0, 1.0)
    assert torquer.noise == 0.02
    assert torquer.bias == -0.01

    torquer.noise = 0.05
    torquer.bias = 0.03
    assert torquer.noise == 0.05
    assert torquer.bias == 0.03

    with pytest.raises(ValueError):
        torquer.noise = -0.1


@pytest.mark.parametrize("bad", (0.0, -1.0, float("nan"), float("inf")))
def test_max_dipole_setter_rejects_what_the_constructor_rejects(
    subsystem_backend: Any, bad: float
) -> None:
    torquer = subsystem_backend.Magnetorquer((0, 0, 0), (0, 0, 1), 0.25)
    with pytest.raises(ValueError, match="^max_dipole must be finite and positive$"):
        torquer.max_dipole = bad
    assert torquer.max_dipole == 0.25
    torquer.max_dipole = 0.5
    assert torquer.max_dipole == 0.5
