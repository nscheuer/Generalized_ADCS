"""Six-state GCRF orbit EKF with GNSS updates (the 0.2.2 ``Orbit_EKF``)."""

import numpy as np

from .base import ORBIT_EKF, OrbitEstimator


class OrbitEKF(OrbitEstimator):
    """Extended Kalman filter on ``x = [r, v]`` in GCRF with GNSS readings.

    Prediction is one RK4 step of point-mass gravity plus J2
    (``gravity_degree=2``, the default) or point-mass gravity alone
    (``gravity_degree=0``) over the time since the last tick; the covariance
    propagates with the RK4 map's exact state transition matrix and gains the
    discrete ``process_noise`` (6x6, added once per tick) after each
    prediction. The first tick only updates. Each finite GNSS reading is a
    direct measurement of ``x`` (``H = I``) with the receiver's covariance, and
    the update uses the Joseph form. Drag and higher zonal terms are not
    modelled, as in 0.2.2; ``process_noise`` must absorb them.

    References: Montenbruck & Gill, *Satellite Orbits* (2000), ch. 8;
    Tapley, Schutz & Born, *Statistical Orbit Determination* (2004), ch. 4.
    """

    KIND = ORBIT_EKF

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        covariance: np.ndarray,
        process_noise: np.ndarray,
        *,
        gravity_degree: int = 2,
        measurement_noise_frame: str = "sensor",
        record: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            position,
            velocity,
            covariance,
            process_noise,
            gravity_degree=gravity_degree,
            measurement_noise_frame=measurement_noise_frame,
            record=record,
        )
