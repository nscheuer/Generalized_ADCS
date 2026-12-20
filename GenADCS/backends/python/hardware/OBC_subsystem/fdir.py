"""Fault Detection, Isolation, and Recovery (FDIR) monitors for the OBC."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math


class FDIRMonitor:
    """Base class of the built-in FDIR monitors. FDIR rejects other subclasses."""

    name: str


@dataclass(frozen=True, slots=True)
class AngularRateMonitor(FDIRMonitor):
    """Trigger an FDIR fault when the onboard body rate magnitude exceeds ``max_rate`` (rad/s)."""

    max_rate: float
    name: str = "angular_rate"
    target_mode: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_rate) or self.max_rate <= 0.0:
            raise ValueError("max_rate must be finite and positive rad/s")
        if not self.name:
            raise ValueError("monitor name must be nonempty")


@dataclass(frozen=True, slots=True)
class WheelSaturationMonitor(FDIRMonitor):
    """Trigger an FDIR fault when the magnitude of any onboard wheel momentum exceeds ``max_fraction`` of its limit."""

    max_fraction: float
    name: str = "wheel_saturation"
    target_mode: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_fraction) or self.max_fraction <= 0.0:
            raise ValueError("max_fraction must be finite and positive")
        if not self.name:
            raise ValueError("monitor name must be nonempty")


@dataclass(frozen=True, slots=True)
class ACEMonitor(FDIRMonitor):
    """Trigger an FDIR fault when Attitude Control Error exceeds ``max_ace`` (rad).

    ``duration`` debounces the fault: the error must stay above ``max_ace``
    continuously for at least ``duration`` seconds before the monitor trips, so a
    normal slew (which passes through a large error) does not command safe mode.
    ``0.0`` trips on the first tick above the threshold. ``modes`` restricts the
    monitor to the listed OBC modes: a mode is in scope when its full name
    (``PARENT.SUBMODE``), its own name or the name of its top-level mode is
    listed. ``None`` evaluates it in every mode.
    """

    max_ace: float
    name: str = "ace"
    target_mode: str | None = None
    duration: float = 0.0
    modes: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_ace) or self.max_ace <= 0.0:
            raise ValueError("max_ace must be finite and positive rad")
        if not self.name:
            raise ValueError("monitor name must be nonempty")
        if not math.isfinite(self.duration) or self.duration < 0.0:
            raise ValueError("duration must be finite and nonnegative seconds")
        if isinstance(self.modes, (str, bytes)):
            raise TypeError("modes must be a sequence of mode names, such as ('SCIENCE',)")
        if self.modes is not None:
            object.__setattr__(self, "modes", tuple(self.modes))
            if any(not isinstance(mode, str) for mode in self.modes):
                raise TypeError("modes must contain only mode names")
            if not self.modes or any(not m for m in self.modes):
                raise ValueError("modes must be a nonempty tuple of mode names")


@dataclass(frozen=True, slots=True)
class CovarianceMonitor(FDIRMonitor):
    """Trigger an FDIR fault when estimator covariance trace(P) exceeds ``max_trace``."""

    max_trace: float
    name: str = "covariance"
    target_mode: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_trace) or self.max_trace <= 0.0:
            raise ValueError("max_trace must be finite and positive")
        if not self.name:
            raise ValueError("monitor name must be nonempty")


_BUILTIN_MONITORS = (AngularRateMonitor, WheelSaturationMonitor, ACEMonitor, CovarianceMonitor)


@dataclass(frozen=True, slots=True)
class FDIR:
    """Detect faults and command recovery on the OBC.

    Set inhibit_adcs_timeline to discard scheduled ADCS modes and goals while
    the fault is latched. The OBC can still command the ADCS and exit recovery.
    """

    monitors: Sequence[FDIRMonitor] = ()
    safe_mode: str = "safe_mode"
    inhibit_adcs_timeline: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "monitors", tuple(self.monitors))
        if type(self.inhibit_adcs_timeline) is not bool:
            raise TypeError("inhibit_adcs_timeline must be a bool")
        if not self.safe_mode:
            raise ValueError("safe_mode must be a nonempty mode name")
        seen: set[str] = set()
        for monitor in self.monitors:
            # Only the built-in monitors compile, as on the C++ and Rust backends.
            if not isinstance(monitor, _BUILTIN_MONITORS):
                raise TypeError(f"unsupported FDIR monitor: {type(monitor).__name__}")
            if monitor.name in seen:
                raise ValueError(f"duplicate FDIR monitor name: {monitor.name!r}")
            seen.add(monitor.name)
