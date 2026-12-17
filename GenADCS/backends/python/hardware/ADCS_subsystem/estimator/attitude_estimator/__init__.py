"""Attitude estimators.

The estimator classes are the public interface. The single-step functions
(``predict``, ``correct``, ``step``, ``ukf_step`` and the like) are internal:
their arguments differ between backends and can change without notice.
"""

from .attitude_batched_ukf import AttitudeBatchedUKF
from .attitude_determination import (
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeTRIAD,
    quest,
    triad,
)
from .attitude_ekf import AttitudeEKF
from .attitude_mekf import (
    AttitudeMEKF,
    correct,
    correct_gyro,
    correct_star_tracker,
    predict,
    step,
)
from .attitude_sequential_srukf import AttitudeSequentialSRUKF
from .attitude_sequential_ukf import AttitudeSequentialUKF
from .augmented_attitude_mekf import (
    AugmentedAttitudeMEKF,
    correct_augmented,
    predict_augmented,
    step_augmented,
)
from .augmented_attitude_srukf import (
    AugmentedAttitudeSRUKF,
    predict_augmented_srukf,
    step_augmented_srukf,
)
from .augmented_attitude_ukf import (
    AugmentedAttitudeUKF,
    predict_augmented_ukf,
    step_augmented_ukf,
)
from .base import AttitudeEstimator
from .custom import CustomEstimator, EstimatorInput
from .handoff import (
    AttitudeEstimate,
    EstimateHandoffReport,
    estimate_layout,
    export_estimate_arrays,
    import_estimate_arrays,
)

__all__ = [
    "AttitudeBatchedUKF",
    "AttitudeEKF",
    "AttitudeEstimate",
    "AttitudeEstimator",
    "AttitudeMEKF",
    "AttitudeQUEST",
    "AttitudeREQUEST",
    "AttitudeSequentialSRUKF",
    "AttitudeSequentialUKF",
    "AttitudeTRIAD",
    "AugmentedAttitudeMEKF",
    "AugmentedAttitudeSRUKF",
    "AugmentedAttitudeUKF",
    "CustomEstimator",
    "EstimateHandoffReport",
    "EstimatorInput",
    "correct",
    "correct_augmented",
    "correct_gyro",
    "correct_star_tracker",
    "estimate_layout",
    "export_estimate_arrays",
    "import_estimate_arrays",
    "predict",
    "predict_augmented",
    "predict_augmented_srukf",
    "predict_augmented_ukf",
    "quest",
    "step",
    "step_augmented",
    "step_augmented_srukf",
    "step_augmented_ukf",
    "triad",
]
