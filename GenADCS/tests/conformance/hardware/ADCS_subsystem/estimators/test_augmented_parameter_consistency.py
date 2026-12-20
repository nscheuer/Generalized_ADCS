"""Independent convergence and covariance checks for three augmented parameter blocks.

Each trial draws the full initial error and has independent gyro noise. Known
torques along three axes excite all six independent inertia entries. Changing
the reference field separates dipole torque from constant body torque.
These piecewise constant inputs isolate the identification problem.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import IGRF14, Environment, Gyroscope, Magnetometer
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import prepare_sensors
from GenADCS.backends.shared._runtime_spec import SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER

# The CI environment installs SciPy without its optional type stubs.
solve_ivp = import_module("scipy.integrate").solve_ivp
Rotation = import_module("scipy.spatial.transform").Rotation
chi2 = import_module("scipy.stats").chi2

Q = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
NOISE = 1e-6
TRIALS = 64
J0 = np.diag([0.9, 1.0, 1.1])
# Rotation vector, body rate, diagonal and off-diagonal inertia, dipole, torque.
# Small initial errors keep the dynamics close to the linear Gaussian regime.
SIGMA = np.repeat([1e-5, 1e-6, 0.005, 0.005, 0.1, 5e-6], 3)
Trial = tuple[np.ndarray, np.ndarray]
TORQUES = 1e-3 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
FIELDS = 5e-5 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [-1, 0, 0], [0, 1, 0]])


def _measurements(rng: np.random.Generator, error: np.ndarray) -> np.ndarray:
    """Integrate Euler's equation and the inertial-to-body DCM independently."""
    xx, yy, zz, xy, xz, yz = error[6:12]
    inertia = J0 + np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    dipole, disturbance = error[12:15], error[15:]
    state = np.r_[Rotation.from_rotvec(error[:3]).as_matrix().ravel(), error[3:6]]

    def dynamics(_t: float, y: np.ndarray, torque: np.ndarray, field: np.ndarray) -> np.ndarray:
        c = y[:9].reshape(3, 3)
        w = y[9:]
        total = torque + disturbance + np.cross(dipole, c @ field)
        dw = np.linalg.solve(inertia, total - np.cross(w, inertia @ w))
        # dC/dt = -[w]x C, with the cross product applied to each column.
        return np.r_[-np.cross(w, c.T).T.ravel(), dw]

    readings: list[np.ndarray] = []
    for torque, field in zip(TORQUES, FIELDS, strict=True):
        sol = solve_ivp(
            dynamics, (0, 1), state, args=(torque, field), method="DOP853", rtol=1e-11, atol=1e-13
        )
        assert sol.success
        state = sol.y[:, -1]
        readings.append(state[9:] + rng.normal(0, NOISE, 3))
    return np.array(readings)


def _sensors(module: Any, cpp: bool) -> tuple[list[Any], Any]:
    # Only the gyro is sampled. The magnetometer supplies the reference
    # field for the dipole prediction, with no independent vector update.
    if cpp:
        gyro = module._attitude_estimator.Sensor()
        gyro.code = SENSOR_GYROSCOPE
        gyro.offset = 0
        gyro.noise_cholesky = NOISE * np.eye(3)
        gyro.noise_std = NOISE
        mag = module._attitude_estimator.Sensor()
        mag.code = SENSOR_MAGNETOMETER
        mag.offset = 3
        mag.noise_cholesky = 1e-7 * np.eye(3)
        return [gyro, mag], [gyro, mag]
    devices = [
        Gyroscope(ZERO, Q, Q, 1.0, NOISE**2 * np.eye(3), ZERO),
        Magnetometer(ZERO, Q, Q, 1.0, 1e-14 * np.eye(3), ZERO),
    ]
    return devices, prepare_sensors(devices, Environment(magnetic_field=IGRF14()))


@pytest.fixture(scope="module")
def trials() -> list[Trial]:
    rng = np.random.default_rng(1041)
    errors = rng.normal(size=(TRIALS, 18)) * SIGMA
    return [(e[6:], _measurements(rng, e)) for e in errors]


@pytest.mark.parametrize(
    "kind, kernel",
    [
        ("AugmentedAttitudeMEKF", "step_augmented"),
        ("AugmentedAttitudeUKF", "step_augmented_ukf"),
        ("AugmentedAttitudeSRUKF", "step_augmented_srukf"),
    ],
)
def test_parameter_consistency(
    adcs_api: ModuleType, trials: list[Trial], kind: str, kernel: str
) -> None:
    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    step = getattr(module, kernel)
    cpp = ".cpp." in adcs_api.__name__
    sensors, config = _sensors(module, cpp)
    estimator = getattr(adcs_api, kind)(
        Q,
        ZERO,
        np.diag(SIGMA**2),
        0.0,
        estimate_inertia=True,
        initial_inertia=J0,
        estimate_residual_dipole=True,
        estimate_external_torque=True,
    )
    initial, psd, meta, bias_map, inertia = estimator.build_augmented_config(sensors=sensors)
    errors: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    for delta, readings in trials:
        q, w, p, accel = estimator.prepare()
        parameters = initial.copy()
        for torque, field, reading in zip(TORQUES, FIELDS, readings, strict=True):
            ref = (
                {"mag_field_i": field} if cpp else {"references": np.vstack((field, np.eye(3)[1:]))}
            )
            q, w, parameters, p = step(
                q,
                w,
                parameters,
                p,
                accel,
                psd,
                meta,
                bias_map,
                inertia,
                torque,
                ZERO,
                1.0,
                np.r_[reading, [np.nan] * 3],
                config,
                **ref,
            )
        errors.append(parameters - (initial + delta))
        covariances.append(p[6:, 6:])
    # A frozen estimate can have a perfectly consistent prior. Require actual
    # improvement on every component as well as consistency of each block.
    posterior_errors = np.array(errors)
    prior_errors = np.array([delta for delta, _ in trials])
    rms_ratio = np.linalg.norm(posterior_errors, axis=0) / np.linalg.norm(prior_errors, axis=0)
    assert np.all(rms_ratio < 0.6), rms_ratio

    # Count only the final error from each independent trial. Marginal NEES
    # uses the inverse of the corresponding covariance block.
    # As in test_rate_consistency, allow a conservative two-sided tail
    # probability for this deterministic ensemble and the small nonlinearity.
    covariance = np.array(covariances)
    for name, block in (
        ("inertia", slice(0, 6)),
        ("dipole", slice(6, 9)),
        ("torque", slice(9, 12)),
    ):
        error = posterior_errors[:, block]
        marginal = covariance[:, block, block]
        np.testing.assert_allclose(marginal, marginal.transpose(0, 2, 1), atol=1e-16)
        z = np.linalg.solve(np.linalg.cholesky(marginal), error[..., None])
        total = np.sum(z**2)
        low, high = chi2.interval(1 - 1e-6, df=TRIALS * error.shape[1])
        assert low < total < high, (name, total / TRIALS)
