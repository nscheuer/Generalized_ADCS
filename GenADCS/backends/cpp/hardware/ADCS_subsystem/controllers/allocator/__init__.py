"""C++ backend reaction-wheel torque allocators."""

from ..._adcs_subsystem import (
    Allocator,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    allocate_l2,
    allocate_linfinity,
    allocate_lp,
)

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
]
