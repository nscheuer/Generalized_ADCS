"""Shared input contract for compiled attitude estimators.

The Python object validates initial data once. Simulation loops use only its
numeric arrays and the compiled kernels supplied by a concrete estimator.
"""

import numpy as np

from .process_model import DISTURBANCE_TORQUES, PROPAGATION_MODES


def _validate_psd(value: np.ndarray, name: str) -> None:
    """Test in correlation units so a large variance cannot hide a bad small one."""
    diagonal = np.diag(value)
    zero = diagonal == 0
    if (
        not np.isfinite(value).all()
        or np.any(diagonal < 0)
        or np.any(value[zero, :] != 0)
        or np.any(value[:, zero] != 0)
    ):
        raise ValueError(f"{name} must be finite, symmetric and positive semidefinite")
    # Rows and columns with zero variance are already zero.
    scale = np.sqrt(np.where(zero, 1.0, diagonal))
    with np.errstate(over="ignore"):
        corr = value / scale[:, None] / scale[None, :]
    tol = 64 * len(value) * np.finfo(np.float64).eps
    if (
        np.any(np.abs(corr) > 1 + tol)
        or np.any(np.abs(corr - corr.T) > tol)
        or np.linalg.eigvalsh((corr + corr.T) * 0.5)[0] < -tol
    ):
        raise ValueError(f"{name} must be finite, symmetric and positive semidefinite")


class AttitudeEstimator:
    """Shared validated inputs for attitude estimators with variable covariance size.

    The initial covariance and angular acceleration spectral density must
    be symmetric and positive semidefinite. A zero variance requires a zero
    row and column. Validation scales positive variances to one so changing
    units does not hide a negative eigenvalue in a low-variance coordinate.

    The plain and augmented filters share these propagation options
    in simulation. Estimating inertia, dipole or torque requires dynamics.

    :param propagation: ``"dynamics"`` (default, as v0.2.2) propagates the
        mean with the rigid-body dynamics of the estimator model: nominal
        inertia, the commanded wheel torques and magnetorquer dipoles held
        over the step, the simulated (true) wheel momentum as the augmented
        filters use (there is no wheel-speed sensor model yet) and the
        configured disturbance torques. ``"constant_rate"`` keeps the body rate constant
        with white angular acceleration.
    :param inertia: Estimator inertia [kg m^2] including the wheel rotors.
        ``None`` uses the simulated satellite's inertia.
    :param disturbance_torques: Disturbance torques the estimator models, any
        of ``"gravity_gradient"``, ``"residual_dipole"``, ``"drag"``,
        ``"srp"`` and ``"thruster"``. Evaluated with the simulated satellite's
        nominal parameters. Default none, as v0.2.2.
    :param control_noise: One-sigma command noise per actuator, wheels first
        [N m] then magnetorquers [A m^2], entered as a held input error.
        ``None`` uses each actuator's ``noise``. The simulated truth does
        not inject actuator noise yet, so a nonzero ``noise`` only widens
        the estimator's process noise.
    """

    DIAGNOSTIC_FIELDS = frozenset(
        (
            "estimated_attitude",
            "estimated_rate",
            "estimated_attitude_covariance",
            "estimated_rate_covariance",
            "measurement_innovation",
            "measurement_innovation_covariance",
            "normalized_innovation_squared",
            "normalized_estimation_error_squared",
            "measurement_residual",
            "kalman_gain",
            "expected_reading_missing",
            "skipped_measurements",
        )
    )
    COVARIANCE_SIZE: int | None = 6

    def __init__(
        self,
        quaternion: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
        acceleration_psd: float | np.ndarray,
        *,
        record: tuple[str, ...] = (),
        propagation: str = "dynamics",
        inertia: np.ndarray | None = None,
        disturbance_torques: tuple[str, ...] = (),
        control_noise: np.ndarray | None = None,
    ) -> None:
        q = np.asarray(quaternion, dtype=np.float64)
        w = np.asarray(rate, dtype=np.float64)
        p = np.asarray(covariance, dtype=np.float64)
        a = np.asarray(acceleration_psd, dtype=np.float64)
        if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0:
            raise ValueError("quaternion must be a finite nonzero Hamilton 4-vector")
        if w.shape != (3,) or not np.all(np.isfinite(w)):
            raise ValueError("rate must be a finite 3-vector")
        size = self.COVARIANCE_SIZE
        if size is not None:
            if p.shape != (size, size):
                raise ValueError(f"covariance must be a finite symmetric {size}x{size} matrix")
        elif p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 6:
            raise ValueError("covariance must be a finite symmetric NxN matrix with N >= 6")
        _validate_psd(p, "covariance")
        if a.ndim == 0:
            a = np.eye(3) * float(a)
        if a.shape != (3, 3):
            raise ValueError("acceleration_psd must be a finite symmetric 3x3 matrix")
        _validate_psd(a, "acceleration_psd")
        self.quaternion = np.ascontiguousarray(q / np.linalg.norm(q))
        self.rate = np.ascontiguousarray(w)
        self.covariance = np.ascontiguousarray(p)
        self.acceleration_psd = np.ascontiguousarray(a)
        self.record = frozenset(record)
        unknown = self.record - self.DIAGNOSTIC_FIELDS
        if unknown:
            raise ValueError(f"unknown estimator diagnostic fields: {sorted(unknown)}")
        if propagation not in PROPAGATION_MODES:
            raise ValueError(f"propagation must be one of {PROPAGATION_MODES}")
        self.propagation = propagation
        if inertia is None:
            self.inertia = None
        else:
            j = np.asarray(inertia, dtype=np.float64)
            if (
                j.shape != (3, 3)
                or not np.all(np.isfinite(j))
                or not np.allclose(j, j.T)
                or np.linalg.eigvalsh(j).min() <= 0.0
            ):
                raise ValueError("inertia must be a finite symmetric positive definite 3x3 matrix")
            self.inertia = np.ascontiguousarray(0.5 * (j + j.T))
        names = tuple(disturbance_torques)
        if any(name not in DISTURBANCE_TORQUES for name in names) or len(set(names)) != len(names):
            raise ValueError(
                f"disturbance_torques must be distinct names from {DISTURBANCE_TORQUES}"
            )
        self.disturbance_torques = names
        if control_noise is None:
            self.control_noise = None
        else:
            noise = np.asarray(control_noise, dtype=np.float64)
            if noise.ndim != 1 or not np.all(np.isfinite(noise)) or np.any(noise < 0.0):
                raise ValueError("control_noise must be a finite nonnegative 1-D array")
            self.control_noise = np.ascontiguousarray(noise)

    def prepare(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return independent numeric state for one simulation run."""
        return (
            self.quaternion.copy(),
            self.rate.copy(),
            self.covariance.copy(),
            self.acceleration_psd.copy(),
        )



class AttitudeFilter(AttitudeEstimator):
    """A recursive filter with a configurable prior for manual handoff."""

    def export_estimate(self, sensors=None):
        """Return the configured initial estimate as an ``AttitudeEstimate``.

        ``sensors`` (a sensor list or an ``ADCSSubsystem``) names the
        ``sensor_bias:<i>`` blocks; augmented filters that estimate sensor
        biases need it.
        """
        from .handoff import export_estimate

        return export_estimate(self, sensors)

    def import_estimate(self, estimate, sensors=None):
        """Return ``(estimator, report)``: a copy started from ``estimate``.

        Blocks in both are copied with their cross-covariance; blocks only
        this estimator has keep its own prior with zero cross-covariance;
        blocks only the estimate has are dropped. Settings such as noise PSDs
        and UKF parameters are kept.
        """
        from .handoff import import_estimate

        return import_estimate(self, estimate, sensors)
