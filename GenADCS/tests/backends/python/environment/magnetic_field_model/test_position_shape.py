"""The Python field kernel validates the rank before indexing a position."""

import numpy as np
import pytest

from GenADCS.backends.python.environment.magnetic_field_model.magnetic_field_model import (
    magnetic_field_inertial_tesla,
)


@pytest.mark.parametrize("shape", ((), (3, 1), (1, 3)))
def test_position_must_be_one_dimensional(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="position must have shape"):
        magnetic_field_inertial_tesla(np.ones(shape), 2_461_000.5, np.eye(2), np.eye(2), 1)
