"""Rust-backed hardware components."""

from GenADCS.backends.shared.wheel_speed import WheelSpeedSensor

_CONTROLLER_NAMES = {
    "Controller",
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "Wisniewski",
    "WisniewskiPD",
    "MagSpin",
    "AttitudeController",
    "Feedforward",
    "Passthrough",
    "Feedback",
    "MRPFeedbackLinearized",
    "QuaternionPD",
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "Desaturation",
    "NoDesaturation",
    "HoganSchaubManagement",
}

_OBC_NAMES = {
    "OBCSubsystem",
    "OBCStateMachine",
    "Mode",
    "Transition",
    "Trigger",
    "Telecommand",
    "InFOV",
    "Completion",
    "After",
    "FDIRTriggered",
    "FDIR",
    "FDIRMonitor",
    "AngularRateMonitor",
    "WheelSaturationMonitor",
    "ACEMonitor",
    "CovarianceMonitor",
    "HoldFor",
    "MissionTimeAfter",
    "GroundStationElevationAbove",
    "SunAngleBelow",
    "SunAngleAbove",
    "AltitudeBelow",
    "AltitudeAbove",
    "WheelSaturationBelow",
    "WheelSaturationAbove",
    "RateErrorBelow",
    "RateErrorAbove",
    "EstimatorFailed",
    "EstimatorValid",
    "And",
    "Or",
    "Not",
    "Unavailable",
    "RateBelow",
    "RateAbove",
    "ACEBelow",
    "ACEAbove",
    "WheelAbove",
    "WheelBelow",
    "CovarianceAbove",
    "CovarianceBelow",
    "InEclipse",
}

__all__ = [
    "Satellite",
    "SatelliteGeometry",
    "SatellitePanel",
    "ADCSMode",
    "ADCSStateMachine",
    "ADCSSubsystem",
    "Magnetorquer",
    "ReactionWheel",
    "Thruster",
    "WheelSpeedSensor",
    *_CONTROLLER_NAMES,
    *_OBC_NAMES,
]


def __getattr__(name):
    if name == "Satellite":
        from .satellite import Satellite
        return Satellite
    if name in ("SatelliteGeometry", "SatellitePanel"):
        from . import satellite_geometry
        return getattr(satellite_geometry, name)
    if name in ("ADCSMode", "ADCSStateMachine", "ADCSSubsystem", "Magnetorquer", "ReactionWheel", "Thruster") or name in _CONTROLLER_NAMES:
        from . import ADCS_subsystem
        return getattr(ADCS_subsystem, name)
    if name in _OBC_NAMES:
        from . import OBC_subsystem
        if name == "OBCStateMachine":
            return getattr(OBC_subsystem, "StateMachine")
        return getattr(OBC_subsystem, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
