"""Built-in estimator identities shared by the three simulators.

Each backend selects a compiled estimator kernel from the estimator's class.
A subclass would run that kernel and skip its overrides, even when it keeps
the built-in name, so only an exported class is accepted.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from types import ModuleType

ATTITUDE_ESTIMATORS = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeSequentialSRUKF",
    "AttitudeBatchedUKF",
    "AugmentedAttitudeMEKF",
    "AugmentedAttitudeUKF",
    "AugmentedAttitudeSRUKF",
    "AttitudeQUEST",
    "AttitudeTRIAD",
    "AttitudeREQUEST",
)
ORBIT_ESTIMATORS = ("OrbitEKF", "OrbitGNSS")

_ATTITUDE_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)
_ORBIT_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.orbit_estimator",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)


@lru_cache(maxsize=16)
def _registry(names: tuple[str, ...], *modules: ModuleType) -> dict[type, str]:
    registry: dict[type, str] = {}
    for module in modules:
        for name in names:
            cls = getattr(module, name, None)
            if isinstance(cls, type):
                registry[cls] = name
    return registry


def _kind(estimator: object, names: tuple[str, ...], paths: tuple[str, ...]) -> str | None:
    modules = (sys.modules.get(path) for path in paths)
    loaded = (module for module in modules if module is not None)
    return _registry(names, *loaded).get(type(estimator))


def estimator_kind(estimator: object) -> str:
    """Resolve an exact exported attitude estimator class without importing optional modules."""
    kind = _kind(estimator, ATTITUDE_ESTIMATORS, _ATTITUDE_MODULES)
    if kind is None:
        supported = ", ".join(ATTITUDE_ESTIMATORS)
        raise NotImplementedError(
            f"Estimator {type(estimator).__name__!r} cannot be compiled. Use a built-in "
            f"estimator class ({supported}), or CustomEstimator on the Python backend. "
            "Subclass overrides do not run during simulation."
        )
    return kind


def orbit_estimator_kind(estimator: object) -> str:
    """Resolve an exact exported orbit estimator class without importing optional modules."""
    kind = _kind(estimator, ORBIT_ESTIMATORS, _ORBIT_MODULES)
    if kind is None:
        supported = ", ".join(ORBIT_ESTIMATORS)
        raise NotImplementedError(
            f"Orbit estimator {type(estimator).__name__!r} cannot be compiled. Use a built-in "
            f"orbit estimator class ({supported}). Subclass overrides do not run during "
            "simulation."
        )
    return kind
