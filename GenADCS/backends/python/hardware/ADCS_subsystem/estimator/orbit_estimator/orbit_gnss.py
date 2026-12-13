"""GNSS pass-through orbit estimator (the 0.2.2 ``Orbit_GPS``)."""

import numpy as np

from .base import ORBIT_GNSS, OrbitEstimator


class OrbitGNSS(OrbitEstimator):
    """Use the newest GNSS reading as the orbit estimate, with no dynamics.

    At each GNSS tick the estimate becomes the first enabled receiver's finite
    reading ``[r, v]`` (GCRF) and the covariance becomes that receiver's
    measurement covariance. Between readings, and while every receiver is
    masked, the last estimate is held. Before the first reading there is no
    estimate (NaN) and consumers fall back to the true orbit.
    """

    KIND = ORBIT_GNSS

    def __init__(
        self,
        *,
        measurement_noise_frame: str = "sensor",
        record: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            np.full(3, np.nan),
            np.full(3, np.nan),
            np.full((6, 6), np.nan),
            np.zeros((6, 6)),
            gravity_degree=0,
            measurement_noise_frame=measurement_noise_frame,
            record=record,
            require_finite=False,
        )
