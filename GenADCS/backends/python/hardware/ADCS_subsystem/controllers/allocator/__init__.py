"""Torque allocation components for AttitudeController."""

from .allocator import ALLOC_L2, ALLOC_LINFINITY, ALLOC_LP, Allocator
from .l2allocator import L2Allocator, allocate_l2
from .linftyallocator import LInfinityAllocator, allocate_linfinity
from .lpallocator import LPAllocator, allocate_lp

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "ALLOC_L2",
    "ALLOC_LINFINITY",
    "ALLOC_LP",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
]
