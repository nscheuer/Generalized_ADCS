"""Rotation constructors take one quaternion rather than a packed state."""

from typing import Any

import numpy as np
import pytest


@pytest.mark.parametrize("modified", [False, True])
def test_quaternion_array_input(rotations: Any, modified: bool) -> None:
    cls = rotations.Modified_Rodriguez_Parameters if modified else rotations.Rodriguez_Parameters
    q = np.array([1.0, 0.0, 1.0, 0.0])
    expected = np.sqrt(2.0) - 1.0 if modified else 1.0
    np.testing.assert_allclose(cls.from_quaternion_array(q).components, [0.0, expected, 0.0])
    for invalid in (
        np.r_[q / np.sqrt(2.0), 0.0, 1.0, 0.0],
        q[:3],
        q.reshape(2, 2),
        np.zeros(4),
        np.array([1.0, 0.0, np.nan, 0.0]),
        np.array([1.0, 0.0, np.inf, 0.0]),
    ):
        with pytest.raises((ValueError, TypeError)):
            cls.from_quaternion_array(invalid)
