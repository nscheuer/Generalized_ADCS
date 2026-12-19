"""Names for the estimator's packed rows and per-step diagnostic view.

Resolve the field registry once at import. Numba kernels see only constant
integers and slices. The estimator mask is separate from the control mask.
"""

from .field_specs import FIELD_SPECS, packed_columns

LOG_ATTITUDE = FIELD_SPECS["estimated_attitude"].python_bit
LOG_RATE = FIELD_SPECS["estimated_rate"].python_bit
LOG_ATTITUDE_COV = FIELD_SPECS["estimated_attitude_covariance"].python_bit
LOG_RATE_COV = FIELD_SPECS["estimated_rate_covariance"].python_bit
LOG_INNOVATION = FIELD_SPECS["measurement_innovation"].python_bit
LOG_INNOVATION_COV = FIELD_SPECS["measurement_innovation_covariance"].python_bit
LOG_NIS = FIELD_SPECS["normalized_innovation_squared"].python_bit
LOG_NEES = FIELD_SPECS["normalized_estimation_error_squared"].python_bit
LOG_RESIDUAL = FIELD_SPECS["measurement_residual"].python_bit
LOG_GAIN = FIELD_SPECS["kalman_gain"].python_bit
LOG_COVARIANCE = FIELD_SPECS["estimated_covariance"].python_bit
LOG_MISSING = FIELD_SPECS["expected_reading_missing"].python_bit
LOG_SKIPPED = FIELD_SPECS["skipped_measurements"].python_bit
MEASUREMENT_MASK = LOG_INNOVATION | LOG_INNOVATION_COV | LOG_NIS | LOG_RESIDUAL | LOG_GAIN
DIAGNOSTICS_MASK = MEASUREMENT_MASK | LOG_NEES | LOG_ATTITUDE_COV | LOG_RATE_COV
KALMAN_ONLY = MEASUREMENT_MASK | LOG_NEES | LOG_SKIPPED

# Absolute positions in a recorded row. The small covariance fits before
# the diagnostics. Larger covariances follow the variable augmented block.
_columns = packed_columns("estimate", "diagnostic")
ATTITUDE = _columns["estimated_attitude"]
RATE = _columns["estimated_rate"]
SMALL_COV_START = RATE.stop
DIAGNOSTIC_START = _columns["measurement_innovation"].start
NEES_COLUMN = _columns["normalized_estimation_error_squared"].start
ATTITUDE_COV = _columns["estimated_attitude_covariance"]
RATE_COV = _columns["estimated_rate_covariance"]
AUGMENTED_START = RATE_COV.stop
MEASUREMENT_COLUMNS = slice(DIAGNOSTIC_START, ATTITUDE_COV.start)


def _relative(field: str) -> slice:
    """Within a filter kernel, column zero is the first innovation entry."""
    block = _columns[field]
    return slice(block.start - DIAGNOSTIC_START, block.stop - DIAGNOSTIC_START)


INNOVATION = _relative("measurement_innovation")
INNOVATION_COV = _relative("measurement_innovation_covariance")
NIS = _relative("normalized_innovation_squared").start
NEES = _relative("normalized_estimation_error_squared").start
RESIDUAL = _relative("measurement_residual")
GAIN = _relative("kalman_gain")
DIAG_ATTITUDE_COV = _relative("estimated_attitude_covariance")
DIAG_RATE_COV = _relative("estimated_rate_covariance")
