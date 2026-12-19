"""Numeric sensor settings passed to the compiled loops."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class SensorConfig(NamedTuple):
    """The sensors of one subsystem as arrays, one row per sensor in list order."""

    code: NDArray[np.int64]  # kind, an index into SENSOR_NAMES
    orientation: NDArray[np.float64]
    misalignment: NDArray[np.float64]
    bias: NDArray[np.float64]  # starting bias; an estimator reads its own model's
    chol: NDArray[np.float64]  # lower Cholesky factor of the noise covariance
    normal: NDArray[np.float64]  # coarse Sun sensors only
    fov: NDArray[np.float64]  # half angles; a star tracker's second entry is its Earth-limb margin
    scalars: NDArray[np.float64]  # limit, then optical sensitivity/noise or filter policy/inflation
    enabled: NDArray[np.bool_]
    offsets: NDArray[np.int64]  # first column of each reading
    counts: NDArray[np.int64]  # columns used by each kind
    starts: NDArray[np.int64]  # first column of each kind
