"""ADCS control laws."""

from .allocator import Allocator, L2Allocator, LInfinityAllocator
from .attitude_controller import AttitudeController
from .bcross import BCross
from .bdot import BDot
from .controller import Controller, NoController
from .desaturation import Desaturation, HoganSchaubManagement, NoDesaturation
from .feedback import Feedback, MRPFeedbackLinearized
from .feedforward import Feedforward, Passthrough
from .lovera import Lovera
from .sunmagspin import SunMagSpin
from .wisniewski import Wisniewski

__all__ = [
    "Controller",
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "SunMagSpin",
    "Wisniewski",
    "AttitudeController",
    "Feedforward",
    "Passthrough",
    "Feedback",
    "MRPFeedbackLinearized",
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "Desaturation",
    "NoDesaturation",
    "HoganSchaubManagement",
]
