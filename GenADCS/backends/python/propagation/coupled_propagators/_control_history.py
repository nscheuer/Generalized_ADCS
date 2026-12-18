"""Allocate optional control histories for coupled simulations."""

import numpy as np
from numba.extending import register_jitable


@register_jitable
def control_history(
    rows: int,
    has_sm: bool,
    ctrl_log_flags: int,
    wheel_count: int,
    dipole_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep disabled logs empty, with the column layout used by record_control_row."""
    sm_trace = (
        np.full((rows, 4), -1, dtype=np.int64) if has_sm else np.empty((0, 4), dtype=np.int64)
    )
    ctrl_log = (
        np.full((rows, 20), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 31)
        else np.empty((0, 20), dtype=np.float64)
    )
    cmd_wheel_log = (
        np.full((rows, wheel_count), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 32)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_dipole_log = (
        np.full((rows, dipole_count), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 64)
        else np.empty((0, 0), dtype=np.float64)
    )
    return sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log
