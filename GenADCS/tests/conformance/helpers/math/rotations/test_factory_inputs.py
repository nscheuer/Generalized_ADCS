"""The axis and rotation vector each have one dimension and three components."""

from typing import Any

import numpy as np
import pytest

FACTORIES = ("Quaternion", "DCM", "Rodrigues_Parameters", "Modified_Rodrigues_Parameters")


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("shape", [(0,), (2,), (4,), (1, 3), (3, 1)])
@pytest.mark.parametrize("method", ["from_axis_angle", "from_rotation_vector"])
def test_wrong_vector_shape(
    rotations: Any, name: str, shape: tuple[int, ...], method: str
) -> None:
    factory = getattr(getattr(rotations, name), method)
    args = (0.25,) if method == "from_axis_angle" else ()
    with pytest.raises(ValueError):
        factory(np.ones(shape), *args)


@pytest.mark.parametrize("name", FACTORIES)
def test_flat_rotation_inputs(rotations: Any, name: str) -> None:
    factory = getattr(rotations, name)
    # The reversed array is a non-contiguous vector pointing along +z.
    axis = np.array([1.0, 0.0, 0.0])[::-1]
    turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    np.testing.assert_allclose(
        factory.from_axis_angle(axis, np.pi / 2).to_dcm(), turn, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        factory.from_rotation_vector([0, 0, np.pi / 2]).to_dcm(), turn, atol=1e-14, rtol=0
    )
    with pytest.raises(ValueError):
        factory.from_axis_angle([0, 0, 0], 0.25)
    np.testing.assert_array_equal(
        factory.from_rotation_vector([0, 0, 0]).to_dcm(), np.eye(3)
    )


@pytest.mark.parametrize(
    ("name", "width"),
    [("rotation_vector_to_quaternion", 3), ("quaternion_to_rotation_vector", 4)],
)
@pytest.mark.parametrize("case", ["empty", "short", "long", "column", "row", "nan", "inf", "1e200"])
def test_conversion_rejects_invalid_vector(
    rotations: Any, name: str, width: int, case: str
) -> None:
    source = np.ones(width)
    if case == "empty":
        source = np.empty(0)
    elif case == "short":
        source = source[:-1]
    elif case == "long":
        source = np.ones(width + 1)
    elif case == "column":
        source = source[:, None]
    elif case == "row":
        source = source[None, :]
    else:
        source[-1] = float(case)
    with np.errstate(invalid="ignore", over="ignore"), pytest.raises(ValueError):
        getattr(rotations.quaternion, name)(source)


def test_conversion_reads_noncontiguous_vector(rotations: Any) -> None:
    axis = np.array([np.pi / 2, 0.0, 0.0])[::-1]
    quarter_turn = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    convert = rotations.quaternion
    np.testing.assert_allclose(
        convert.rotation_vector_to_quaternion(axis), quarter_turn, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        convert.quaternion_to_rotation_vector(quarter_turn[::-1]), axis, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("name", FACTORIES)
def test_axis_norm_overflow(rotations: Any, name: str) -> None:
    factory = getattr(rotations, name)
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError):
        factory.from_axis_angle([1.0e200, 0.0, 0.0], 0.25)


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_numeric_conversion_inputs(rotations: Any, dtype: Any) -> None:
    convert = rotations.quaternion
    turn = np.array([0, 0, 1], dtype=dtype)
    np.testing.assert_allclose(
        convert.rotation_vector_to_quaternion(turn),
        [np.cos(0.5), 0.0, 0.0, np.sin(0.5)],
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_array_equal(
        convert.quaternion_to_rotation_vector(np.array([1, 0, 0, 0], dtype=dtype)),
        np.zeros(3),
    )
