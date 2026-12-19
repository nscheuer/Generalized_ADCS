"""C++ translation of GenADCS.backends.python.hardware.ADCS_subsystem."""
from ._adcs_subsystem import ADCSMode, ADCSStateMachine, ADCSSubsystem
from .actuators import Magnetorquer, ReactionWheel, Thruster, WheelSpeedSensor
from .sensors.gyroscope import Gyroscope
from .sensors.magnetometer import Magnetometer
from .sensors.accelerometer import Accelerometer
from .sensors.coarse_sun_sensor import CoarseSunSensor
from .sensors.fine_sun_sensor import FineSunSensor
from .sensors.fine_earth_sensor import FineEarthSensor
from .sensors import GNSS

__all__ = ["ADCSMode", "ADCSStateMachine", "ADCSSubsystem", "Accelerometer", "CoarseSunSensor", "FineEarthSensor", "FineSunSensor", "GNSS", "Gyroscope", "Magnetometer", "Magnetorquer", "ReactionWheel", "Thruster"]

from .estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimator,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeREQUEST,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AttitudeTRIAD,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
    AttitudeEstimate,
    EstimateHandoffReport,
    OrbitEKF,
    OrbitEstimate,
    OrbitEstimator,
    OrbitGNSS,
)
__all__ += [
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
    "OrbitEKF",
    "OrbitEstimate",
    "OrbitEstimator",
    "OrbitGNSS",
]

from .controllers import (
    Allocator,
    AttitudeController,
    BCross,
    BDot,
    Controller,
    Desaturation,
    Feedback,
    Feedforward,
    HoganSchaubManagement,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    Lovera,
    MagSpin,
    MRPFeedbackLinearized,
    NoController,
    NoDesaturation,
    Passthrough,
    QPAllocator,
    QuaternionPD,
    Wisniewski,
    WisniewskiPD,
    allocate_lp,
    allocate_qp,
)
__all__ += [
    "Controller",
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "MagSpin",
    "Wisniewski",
    "WisniewskiPD",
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
    "allocate_lp",
    "allocate_qp",
    "Desaturation",
    "NoDesaturation",
    "WheelSpeedSensor",
    "HoganSchaubManagement",
]
