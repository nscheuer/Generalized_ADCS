"""Counter-based Philox4x32-10 draws for compiled simulation kernels.

Counter words are (sample tick low, sample tick high, sensor index, block).
The 64-bit seed supplies the two key words.  Each stream is independent of
sampling order and of adaptive integrator trial steps.

Philox4x32-10: J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw,
"Parallel random numbers: as easy as 1, 2, 3", SC '11, 2011,
doi:10.1145/2063384.2063405.
"""

import math
from typing import Any, cast

import numpy as np
from numba import njit


@njit(cache=True, nogil=True, inline="always")
def _philox4x32(
    seed: int | np.integer, tick: int | np.integer, sensor: int, block: int
) -> tuple[int, int, int, int]:
    mask = np.uint64(0xFFFFFFFF)
    c0 = np.uint64(tick) & mask
    c1 = (np.uint64(tick) >> np.uint64(32)) & mask
    c2 = np.uint64(sensor) & mask
    c3 = np.uint64(block) & mask
    k0 = np.uint64(seed) & mask
    k1 = (np.uint64(seed) >> np.uint64(32)) & mask
    for _ in range(10):
        p0 = np.uint64(0xD2511F53) * c0
        p1 = np.uint64(0xCD9E8D57) * c2
        c0, c1, c2, c3 = (
            ((p1 >> np.uint64(32)) ^ c1 ^ k0) & mask,
            p1 & mask,
            ((p0 >> np.uint64(32)) ^ c3 ^ k1) & mask,
            p0 & mask,
        )
        k0 = (k0 + np.uint64(0x9E3779B9)) & mask
        k1 = (k1 + np.uint64(0xBB67AE85)) & mask
    return int(c0), int(c1), int(c2), int(c3)


@njit(cache=True, nogil=True)
def standard_normals(
    seed: int | np.integer, tick: int, sensor: int, count: int
) -> np.ndarray:
    r"""Generate standard normal variates from Philox4x32-10 using Box-Muller.

    :param seed: 64-bit unsigned integer seed.
    :type seed: int or np.integer
    :param tick: Sample tick counter.
    :type tick: int
    :param sensor: Stream or sensor identifier.
    :type sensor: int
    :param count: Number of standard normal variates to generate.
    :type count: int

    :return: Array of ``count`` standard normal variates.
    :rtype: np.ndarray
    """
    out = np.empty(count, dtype=np.float64)
    for block in range((count + 3) // 4):
        words = _philox4x32(seed, tick, sensor, block)
        for pair in range(2):
            offset = block * 4 + pair * 2
            if offset >= count:
                break
            u1 = (float(words[2 * pair]) + 0.5) * (1.0 / 4294967296.0)
            u2 = (float(words[2 * pair + 1]) + 0.5) * (1.0 / 4294967296.0)
            radius = math.sqrt(-2.0 * math.log(u1))
            angle = 2.0 * math.pi * u2
            out[offset] = radius * math.cos(angle)
            if offset + 1 < count:
                out[offset + 1] = radius * math.sin(angle)
    return out


def validate_seed(seed: object) -> np.uint64:
    r"""Validate and convert a seed to an unsigned 64-bit integer.

    :param seed: Candidate seed value in ``[0, 2**64)``.
    :type seed: object

    :return: Validated 64-bit unsigned integer seed.
    :rtype: np.uint64
    """
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or not 0 <= int(cast(Any, seed)) < 2**64
    ):
        raise ValueError("seed must be an integer in [0, 2**64)")
    return np.uint64(int(cast(Any, seed)))


def next_draw(owner: Any, count: int) -> np.ndarray:
    r"""Advance the local stream for a standalone noise or sensor object.

    :param owner: Object with a seed, draw counter and optional sensor stream.
    :type owner: Any
    :param count: Number of standard normal variates to draw.
    :type count: int

    :return: Array of ``count`` standard normal variates.
    :rtype: np.ndarray
    """
    tick = getattr(owner, "_random_tick", 0)
    stream = int(getattr(owner, "_measurement_stream", 0x40000000))
    draw = standard_normals(validate_seed(getattr(owner, "seed", 0)), tick, stream, count)
    owner._random_tick = tick + 1
    return draw
