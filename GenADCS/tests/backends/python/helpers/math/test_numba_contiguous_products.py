"""Matrix products in compiled kernels raise no Numba warnings (issue #1042).

Numba warns when ``@`` or ``np.dot`` gets a non-contiguous array, and prints
the warning with raw colour codes on a user's first run. The suite runs with
the JIT off, so the check compiles the kernels in a new interpreter with the
JIT on and an empty cache, passing sliced (layout ``'A'``) operands as the
simulation does.
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

import GenADCS


def _check_no_numba_warnings() -> None:
    from numba.core.errors import NumbaWarning

    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_determination import (
        quest,  # pyright: ignore[reportUnknownVariableType]  (untyped njit kernel)
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
        innovation_nis,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.kernels import (
        gnss_measurement,
        rate_measurement,
        small_rotation_noise_quaternion_from_cholesky,
    )
    from GenADCS.backends.python.helpers.math.matrix_exponential import (
        matrix_exponential,
        van_loan_discretize,
    )

    rng = np.random.default_rng(1042)
    chol = np.tril(rng.normal(size=(7, 7)))  # sliced as the simulation slices it
    draw = rng.normal(size=3)
    identity_q = np.array([1.0, 0.0, 0.0, 0.0])
    f = rng.normal(size=(4, 4))
    s = np.eye(3) + 0.1 * np.ones((3, 3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rate = rate_measurement(
            np.array([0.1, -0.2, 0.3]),
            identity_q,
            identity_q,
            np.zeros(3),
            chol[:3, :3],
            np.inf,
            True,
            True,
            draw,
        )
        gnss = gnss_measurement(
            np.ones(3), np.ones(3), np.zeros(6), chol[:6, :6], True, True, rng.normal(size=6)
        )
        small_rotation_noise_quaternion_from_cholesky(chol[:3, :3], draw)
        exponential = matrix_exponential(5.0 * f)  # norm above theta_13: squarings run
        transition, discrete = van_loan_discretize(f, np.eye(4), 0.5)
        nis = innovation_nis(s, np.array([1.0, 2.0, 3.0]))
        q = quest(np.eye(3), np.eye(3), np.ones(3))
    found = [str(w.message) for w in caught if issubclass(w.category, NumbaWarning)]
    assert not found, found
    np.testing.assert_allclose(rate, np.array([0.1, -0.2, 0.3]) + chol[:3, :3] @ draw, atol=1e-12)
    assert np.all(np.isfinite(gnss))
    assert np.all(np.isfinite(exponential)) and np.all(np.isfinite(discrete))
    np.testing.assert_allclose(transition, matrix_exponential(0.5 * f), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(nis, np.array([1.0, 2.0, 3.0]) @ np.linalg.solve(s, [1.0, 2.0, 3.0]))
    np.testing.assert_allclose(abs(q[0]), 1.0, atol=1e-12)


def test_compiled_matrix_products_raise_no_numba_warning(tmp_path: Path) -> None:
    root = Path(GenADCS.__file__).resolve().parents[1]
    env = dict(os.environ, NUMBA_DISABLE_JIT="0", NUMBA_CACHE_DIR=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, __file__], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr


if __name__ == "__main__":
    _check_no_numba_warnings()
