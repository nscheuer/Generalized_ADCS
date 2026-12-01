"""C++ backend reaction-wheel torque allocators."""

from ..._adcs_subsystem import (
    Allocator,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    QPAllocator,
    allocate_l2,
    allocate_linfinity,
    allocate_lp,
    allocate_qp,
)

__all__ = [
    "Allocator",
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
    "allocate_l2",
    "allocate_linfinity",
    "allocate_lp",
    "allocate_qp",
]
