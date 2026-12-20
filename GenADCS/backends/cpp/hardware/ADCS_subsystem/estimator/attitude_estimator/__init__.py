"""C++ attitude estimators.

The estimator classes are the public interface. The single-step functions
(``predict``, ``correct``, ``step``, ``ukf_step`` and the like) are internal:
their arguments differ between backends and can change without notice.
"""

from ._attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEstimator,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AttitudeTRIAD,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
    Sensor,
    State,
)
from ._attitude_estimator import AttitudeEstimate, EstimateHandoffReport
from ._attitude_estimator import predict, correct, correct_gyro, correct_star_tracker, step
from ._attitude_estimator import (
    censored_gaussian_moments,
    censored_measurement_terms,
    censored_measurement_update,
    non_detection_moments,
    truncated_gaussian_moments,
)
from ._attitude_estimator import batched_ukf_predict, batched_ukf_step, sample_batched_ukf, sample_ekf, sample_srukf, sample_ukf, srukf_predict, srukf_step, ukf_predict, ukf_step
from ._attitude_estimator import (
    predict_augmented,
    correct_augmented,
    step_augmented,
    sample_augmented_mekf,
    predict_augmented_ukf,
    step_augmented_ukf,
    sample_augmented_ukf,
    predict_augmented_srukf,
    step_augmented_srukf,
    sample_augmented_srukf,
)
from ._attitude_estimator import quest, triad

__all__ = [
    "AttitudeEstimator",
    "AttitudeMEKF",
    "AttitudeQUEST",
    "AttitudeREQUEST",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
    "AttitudeTRIAD",
    "AugmentedAttitudeMEKF",
    "AugmentedAttitudeUKF",
    "AugmentedAttitudeSRUKF",
    "AttitudeEstimate",
    "EstimateHandoffReport",
    "Sensor",
    "State",
    "predict",
    "correct",
    "correct_gyro",
    "correct_star_tracker",
    "step",
    "predict_augmented",
    "correct_augmented",
    "step_augmented",
    "sample_augmented_mekf",
    "predict_augmented_ukf",
    "step_augmented_ukf",
    "sample_augmented_ukf",
    "predict_augmented_srukf",
    "step_augmented_srukf",
    "sample_augmented_srukf",
    "sample_ekf",
    "sample_ukf",
    "sample_batched_ukf",
    "sample_srukf",
    "ukf_predict",
    "ukf_step",
    "batched_ukf_predict",
    "batched_ukf_step",
    "srukf_predict",
    "srukf_step",
    "censored_gaussian_moments",
    "censored_measurement_terms",
    "censored_measurement_update",
    "non_detection_moments",
    "truncated_gaussian_moments",
    "quest",
    "triad",
]

# Native objects retain the same simulation configuration round-trip as Python.
import copyreg


def _options(value):
    return (
        value.propagation,
        value.inertia,
        tuple(value.disturbance_torques),
        value.control_noise,
        value.saturation_policy,
        value.saturation_inflation,
    )


def _restore_estimator(cls, q, w, p, a, record, options=("dynamics", None, (), None)):
    propagation, inertia, disturbances, noise, *settings = options
    policy, inflation = settings or ("as_reported", None)
    return cls(
        q,
        w,
        p,
        a,
        record=record,
        propagation=propagation,
        inertia=inertia,
        disturbance_torques=list(disturbances),
        control_noise=noise,
        saturation_policy=policy,
        saturation_inflation=inflation,
    )


def _reduce_estimator(value):
    return (_restore_estimator, (type(value), *value.prepare(), value.record, _options(value)))


def _restore_ukf_kind(cls, q, w, p, a, alpha, beta, kappa, record, options, fine=None):
    propagation, inertia, disturbances, noise, *settings = options
    policy, inflation = settings or ("as_reported", None)
    # The sequential UKF and SRUKF also carry the fine Sun/Earth sensor flags.
    fine_kwargs = {}
    if fine is not None:
        fine_kwargs = {
            "fine_sensor_underweighting": fine[0],
            "fine_sensor_no_reading_update": fine[1],
        }
    return cls(
        q,
        w,
        p,
        a,
        alpha=alpha,
        beta=beta,
        kappa=kappa,
        record=record,
        propagation=propagation,
        inertia=inertia,
        disturbance_torques=list(disturbances),
        control_noise=noise,
        saturation_policy=policy,
        saturation_inflation=inflation,
        **fine_kwargs,
    )


def _reduce_ukf_kind(value):
    fine = None
    if hasattr(value, "fine_sensor_no_reading_update"):
        fine = (value.fine_sensor_underweighting, value.fine_sensor_no_reading_update)
    return (
        _restore_ukf_kind,
        (
            type(value), *value.prepare(), value.alpha, value.beta, value.kappa,
            value.record, _options(value), fine,
        ),
    )


def _restore_augmented_mekf(
    q,
    w,
    p,
    a,
    sensor_bias_psd,
    initial_sensor_bias,
    estimate_inertia,
    initial_inertia,
    inertia_psd,
    estimate_residual_dipole,
    initial_residual_dipole,
    residual_dipole_psd,
    estimate_external_torque,
    initial_external_torque,
    external_torque_psd,
    inertia,
    record,
    propagation="dynamics",
    disturbances=(),
    noise=None,
    policy="as_reported",
    inflation=None,
):
    return AugmentedAttitudeMEKF(
        q, w, p, a,
        sensor_bias_psd=sensor_bias_psd,
        initial_sensor_bias=initial_sensor_bias,
        estimate_inertia=estimate_inertia,
        initial_inertia=initial_inertia,
        inertia_psd=inertia_psd,
        estimate_residual_dipole=estimate_residual_dipole,
        initial_residual_dipole=initial_residual_dipole,
        residual_dipole_psd=residual_dipole_psd,
        estimate_external_torque=estimate_external_torque,
        initial_external_torque=initial_external_torque,
        external_torque_psd=external_torque_psd,
        inertia=inertia,
        record=record,
        propagation=propagation,
        disturbance_torques=list(disturbances),
        control_noise=noise,
        saturation_policy=policy,
        saturation_inflation=inflation,
    )


def _reduce_augmented_mekf(value):
    return (
        _restore_augmented_mekf,
        (
            *value.prepare(),
            value.sensor_bias_psd,
            value.initial_sensor_bias,
            value.estimate_inertia,
            value.initial_inertia,
            value.inertia_psd,
            value.estimate_residual_dipole,
            value.initial_residual_dipole,
            value.residual_dipole_psd,
            value.estimate_external_torque,
            value.initial_external_torque,
            value.external_torque_psd,
            value.inertia,
            value.record,
            value.propagation,
            tuple(value.disturbance_torques),
            value.control_noise,
            value.saturation_policy,
            value.saturation_inflation,
        ),
    )


def _restore_augmented_ukf(
    cls,
    q,
    w,
    p,
    a,
    sensor_bias_psd,
    initial_sensor_bias,
    estimate_inertia,
    initial_inertia,
    inertia_psd,
    estimate_residual_dipole,
    initial_residual_dipole,
    residual_dipole_psd,
    estimate_external_torque,
    initial_external_torque,
    external_torque_psd,
    inertia,
    alpha,
    beta,
    kappa,
    record,
    propagation="dynamics",
    disturbances=(),
    noise=None,
    policy="as_reported",
    inflation=None,
    underweighting=False,
):
    return cls(
        q, w, p, a,
        sensor_bias_psd=sensor_bias_psd,
        initial_sensor_bias=initial_sensor_bias,
        estimate_inertia=estimate_inertia,
        initial_inertia=initial_inertia,
        inertia_psd=inertia_psd,
        estimate_residual_dipole=estimate_residual_dipole,
        initial_residual_dipole=initial_residual_dipole,
        residual_dipole_psd=residual_dipole_psd,
        estimate_external_torque=estimate_external_torque,
        initial_external_torque=initial_external_torque,
        external_torque_psd=external_torque_psd,
        inertia=inertia,
        alpha=alpha,
        beta=beta,
        kappa=kappa,
        fine_sensor_underweighting=underweighting,
        record=record,
        propagation=propagation,
        disturbance_torques=list(disturbances),
        control_noise=noise,
        saturation_policy=policy,
        saturation_inflation=inflation,
    )


def _reduce_augmented_ukf(value):
    return (
        _restore_augmented_ukf,
        (
            type(value),
            *value.prepare(),
            value.sensor_bias_psd,
            value.initial_sensor_bias,
            value.estimate_inertia,
            value.initial_inertia,
            value.inertia_psd,
            value.estimate_residual_dipole,
            value.initial_residual_dipole,
            value.residual_dipole_psd,
            value.estimate_external_torque,
            value.initial_external_torque,
            value.external_torque_psd,
            value.inertia,
            value.alpha,
            value.beta,
            value.kappa,
            value.record,
            value.propagation,
            tuple(value.disturbance_torques),
            value.control_noise,
            value.saturation_policy,
            value.saturation_inflation,
            value.fine_sensor_underweighting,
        ),
    )


copyreg.pickle(AttitudeEstimator, _reduce_estimator)
copyreg.pickle(AttitudeMEKF, _reduce_estimator)
copyreg.pickle(AttitudeEKF, _reduce_estimator)
copyreg.pickle(AttitudeSequentialUKF, _reduce_ukf_kind)
copyreg.pickle(AttitudeBatchedUKF, _reduce_ukf_kind)
copyreg.pickle(AttitudeSequentialSRUKF, _reduce_ukf_kind)
copyreg.pickle(AugmentedAttitudeMEKF, _reduce_augmented_mekf)
copyreg.pickle(AugmentedAttitudeUKF, _reduce_augmented_ukf)
copyreg.pickle(AugmentedAttitudeSRUKF, _reduce_augmented_ukf)

from ._attitude_estimator import sample
