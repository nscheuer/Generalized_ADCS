"""Validate built-in controllers and snapshot their inputs once at setup.

Only exported classes select built-in laws. A Python custom controller keeps
its own callback path and is never converted to a built-in numeric record.
"""

from __future__ import annotations

import sys
from typing import Any, NamedTuple, cast

import numpy as np

_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.controllers",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem._adcs_subsystem",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)
_CONTROLLERS = (
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "Wisniewski",
    "WisniewskiPD",
    "MagSpin",
    "AttitudeController",
)
_STAGES = {
    "feedback": ("MRPFeedbackLinearized", "QuaternionPD"),
    "feedforward": ("Passthrough",),
    "allocator": ("L2Allocator", "LInfinityAllocator", "LPAllocator", "QPAllocator"),
    "desaturation": ("NoDesaturation", "HoganSchaubManagement"),
}

Vec3 = tuple[float, float, float]
Matrix = tuple[Vec3, Vec3, Vec3]


class Inactive(NamedTuple):
    kind: str


class Magnetic(NamedTuple):
    kind: str
    gain: float


class Stabilization(NamedTuple):
    kind: str
    kp: Matrix
    kd: Matrix
    epsilon: float | None
    gyro_compensation: bool


class SlidingMode(NamedTuple):
    kind: str
    lambda_s: Matrix
    lambda_q: Matrix
    gyro_compensation: bool


class Spin(NamedTuple):
    kind: str
    axis: Vec3
    target_momentum: float
    tol_ss: float
    tol_p: float
    k: float
    max_dipole: float | None


class WheelControl(NamedTuple):
    kind: str
    feedback: str
    feedforward: str
    allocator: str
    desaturation: str
    kp: Matrix
    kd: Matrix
    gain: float
    target_momentum: float | tuple[float, ...]
    mtq_gain: float


ControllerRecord = Inactive | Magnetic | Stabilization | SlidingMode | Spin | WheelControl


def _registered(value: object, names: tuple[str, ...]) -> str | None:
    for path in _MODULES:
        module = sys.modules.get(path)
        if module is not None:
            for name in names:
                if type(value) is getattr(module, name, None):
                    return name
    return None


def _stages(ctrl: Any, backend: str) -> dict[str, str]:
    stages: dict[str, str] = {}
    for field, names in _STAGES.items():
        value = getattr(ctrl, field, None)
        if value is None:
            continue
        name = _registered(value, names)
        if name is None:
            raise NotImplementedError(
                f"{field.capitalize()} {type(value).__name__!r} is not supported on the "
                f"{backend} backend (supported: {sorted(names)})."
            )
        stages[field] = name
    for field in _STAGES:
        if field not in stages:
            raise ValueError(f"AttitudeController requires {field}")
    return stages


def _identify(ctrl: Any, backend: str) -> tuple[str, dict[str, str]]:
    kind = _registered(ctrl, _CONTROLLERS)
    if kind is not None:
        return kind, _stages(ctrl, backend) if kind == "AttitudeController" else {}
    # Report an unsupported nested stage by name, even on a controller
    # subclass. Never select an implementation by its class name.
    if any(cls.__name__ == "AttitudeController" for cls in type(ctrl).__mro__):
        _stages(ctrl, backend)
    if backend == "Python":
        raise TypeError("Use CustomController(kernel) to supply a custom control law")
    raise NotImplementedError(
        f"Controller {type(ctrl).__name__!r} is not supported on the {backend} backend "
        f"(supported: {sorted(_CONTROLLERS)})."
    )


def validate_controller(ctrl: Any, backend: str) -> None:
    """Check the selected law without importing an optional native extension."""
    if backend == "Python":
        from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import CustomController

        if isinstance(ctrl, CustomController):
            return
    _identify(ctrl, backend)


def _matrix(value: np.ndarray) -> Matrix:
    return cast(Matrix, tuple(tuple(row) for row in value.tolist()))


def snapshot_controller(ctrl: Any, backend: str) -> Any:
    """Use the public constructors to revalidate inputs changed before a run.

    The Python table consumes this private copy directly. In particular, the
    gains and unit spin axis now reflect the same inputs as the native
    records, even when the caller edited them after constructing a controller.
    """
    from GenADCS.backends.python.hardware.ADCS_subsystem import controllers as laws

    kind, stages = _identify(ctrl, backend)
    if kind == "NoController":
        return laws.NoController()
    if kind in ("BDot", "BCross"):
        return getattr(laws, kind)(ctrl.gain)
    if kind == "Lovera":
        return laws.Lovera(ctrl.kp, ctrl.kd, ctrl.epsilon, ctrl.gyro_compensation)
    if kind == "Wisniewski":
        return laws.Wisniewski(ctrl.lambda_s, ctrl.lambda_q, ctrl.gyro_compensation)
    if kind == "WisniewskiPD":
        return laws.WisniewskiPD(ctrl.kp, ctrl.kd, ctrl.gyro_compensation)
    if kind == "MagSpin":
        return laws.MagSpin(
            np.array(ctrl.axis, dtype=np.float64),
            ctrl.target_momentum,
            ctrl.tol_ss,
            ctrl.tol_p,
            ctrl.k,
            ctrl.max_dipole,
        )
    if kind != "AttitudeController":
        raise NotImplementedError(f"No setup record for {kind}")

    feedback = getattr(laws, stages["feedback"])(ctrl.feedback.kp, ctrl.feedback.kd)
    desat = ctrl.desaturation
    if stages["desaturation"] == "HoganSchaubManagement":
        management = laws.HoganSchaubManagement(desat.gain, desat.target_momentum, desat.mtq_gain)
    elif stages["desaturation"] == "NoDesaturation":
        management = laws.NoDesaturation()
    else:
        raise NotImplementedError(f"Unsupported desaturation: {stages['desaturation']}")
    return laws.AttitudeController(
        feedback,
        getattr(laws, stages["feedforward"])(),
        getattr(laws, stages["allocator"])(),
        management,
    )


def lower_controller(ctrl: Any, backend: str) -> ControllerRecord:
    """Copy validated setup data into immutable native adapter inputs."""
    from GenADCS.backends.python.hardware.ADCS_subsystem import controllers as laws

    law = snapshot_controller(ctrl, backend)
    kind = type(law).__name__
    if isinstance(law, laws.NoController):
        return Inactive(kind)
    if isinstance(law, (laws.BDot, laws.BCross)):
        return Magnetic(kind, law.gain)
    if isinstance(law, laws.Wisniewski):
        lambda_s, lambda_q = law.to_matrices()
        return SlidingMode(kind, _matrix(lambda_s), _matrix(lambda_q), law.gyro_compensation)
    if isinstance(law, (laws.Lovera, laws.WisniewskiPD)):
        epsilon = law.epsilon if isinstance(law, laws.Lovera) else None
        kp, kd = law.to_matrices()
        return Stabilization(kind, _matrix(kp), _matrix(kd), epsilon, law.gyro_compensation)
    if isinstance(law, laws.MagSpin):
        return Spin(
            kind,
            cast(Vec3, tuple(np.asarray(law.axis, dtype=np.float64).tolist())),
            law.target_momentum,
            law.tol_ss,
            law.tol_p,
            law.k,
            law.max_dipole,
        )
    if not isinstance(law, laws.AttitudeController):
        raise NotImplementedError(f"No native adapter for {kind}")

    gain = mtq_gain = 0.0
    target: float | tuple[float, ...] = 0.0
    if isinstance(law.desaturation, laws.HoganSchaubManagement):
        gain, mtq_gain = law.desaturation.gain, law.desaturation.mtq_gain
        value = law.desaturation.target_momentum
        target = tuple(value.tolist()) if isinstance(value, np.ndarray) else value
    kp, kd = law.feedback.to_matrices()
    return WheelControl(
        kind,
        type(law.feedback).__name__,
        type(law.feedforward).__name__,
        type(law.allocator).__name__,
        type(law.desaturation).__name__,
        _matrix(kp),
        _matrix(kd),
        gain,
        target,
        mtq_gain,
    )
