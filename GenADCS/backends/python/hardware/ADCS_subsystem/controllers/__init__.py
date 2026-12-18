"""ADCS control laws."""

from .allocator import Allocator, L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator
from .attitude_controller import AttitudeController
from .bcross import BCross
from .bdot import BDot
from .controller import Controller, NoController
from .custom import ControllerInput, CustomController, PointingKind, PointingReference
from .desaturation import Desaturation, HoganSchaubManagement, NoDesaturation
from .feedback import Feedback, MRPFeedbackLinearized, QuaternionPD
from .feedforward import Feedforward, Passthrough
from .lovera import Lovera
from .magspin import MagSpin
from .wisniewski import Wisniewski
from .wisniewski_pd import WisniewskiPD

__all__ = [
    "Controller",
    "ControllerInput",
    "CustomController",
    "PointingKind",
    "PointingReference",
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
    "Desaturation",
    "NoDesaturation",
    "HoganSchaubManagement",
]
