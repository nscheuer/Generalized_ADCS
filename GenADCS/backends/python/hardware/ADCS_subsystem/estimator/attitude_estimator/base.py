"""Shared input contract for compiled attitude estimators.

The Python object validates initial data once. Simulation loops use only its
numeric arrays and the compiled kernels supplied by a concrete estimator.
"""

import numpy as np

from GenADCS.backends.shared import _runtime_spec as codes

from .process_model import DISTURBANCE_TORQUES, PROPAGATION_MODES, _validated_inertia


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


_SATURATION_CODES = {
    "as_reported": codes.SATURATION_AS_REPORTED,
    "discard": codes.SATURATION_DISCARD,
    "censored": codes.SATURATION_CENSORED,
    "inflate": codes.SATURATION_INFLATE,
}
SATURATION_POLICIES = tuple(_SATURATION_CODES)


def saturation_settings(policy: str, inflation: float | None) -> tuple[int, float]:
    """Validate the onboard interpretation independently of the hardware."""
    if policy not in SATURATION_POLICIES:
        raise ValueError(f"saturation_policy must be one of {SATURATION_POLICIES}")
    if policy == "inflate":
        if inflation is None or not np.isfinite(inflation) or inflation <= 1.0:
            raise ValueError("saturation_inflation must be finite and greater than 1 for inflate")
    elif inflation is not None:
        raise ValueError("saturation_inflation requires saturation_policy='inflate'")
    return _SATURATION_CODES[policy], 1.0 if inflation is None else float(inflation)


class AttitudeEstimator:
    """Shared validated inputs for attitude estimators with variable covariance size.

    The initial covariance and angular acceleration spectral density must
    be symmetric and positive semidefinite. A zero variance requires a zero
    row and column. Validation scales positive variances to one so changing
    units does not hide a negative eigenvalue in a low-variance coordinate.

    The plain and augmented filters share these propagation options
    in simulation. Estimating inertia, dipole or torque requires dynamics.

    :param propagation: ``"dynamics"`` (default) propagates the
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
        nominal parameters. Default none.
    :param saturation_policy: At a gyro or magnetometer rail, discard just
        the affected axes (default), use the reported values ("as_reported"),
        apply a one-sided update ("censored") or inflate their noise ("inflate").
    :param saturation_inflation: Variance multiplier greater than one, required
        only with "inflate". Raw readings and physical biases are unaffected.
    :param control_noise: One-sigma command noise per actuator, wheels first
        [N m] then magnetorquers [A m^2], entered as a held input error.
        ``None`` uses each actuator's ``noise`` from the estimator model.
        A separate model satellite can specify wheel noise for the filter.
        The simulated satellite requires zero wheel noise and bias.
    """

    DIAGNOSTIC_FIELDS = frozenset(
        (
            "estimated_attitude",
            "estimated_rate",
            "estimated_covariance",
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
        saturation_policy: str = "discard",
        saturation_inflation: float | None = None,
    ) -> None:
        saturation_settings(saturation_policy, saturation_inflation)
        self.saturation_policy = saturation_policy
        self.saturation_inflation = saturation_inflation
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
        self.inertia = None if inertia is None else _validated_inertia(inertia)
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
