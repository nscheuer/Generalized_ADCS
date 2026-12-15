"""Philox stream mapping used by compiled sensor sampling."""

import numpy as np
import pytest

from GenADCS.backends.python.helpers.random.philox import (
    _philox4x32,  # pyright: ignore[reportPrivateUsage] -- verifies a published internal test vector.
    standard_normals,
    validate_seed,
)


def test_philox4x32_10_reference_vector() -> None:
    # Random123 Philox4x32-10, zero counter and zero key.
    assert tuple(int(word) for word in _philox4x32(np.uint64(0), 0, 0, 0)) == (
        0x6627E8D5,
        0xE169C58D,
        0xBC57AC4C,
        0x9B00DBD8,
    )


def test_nonzero_counters_and_keys() -> None:
    # https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors#L27-L28
    full = 0xFFFFFFFFFFFFFFFF
    words = _philox4x32(np.uint64(full), np.uint64(full), 0xFFFFFFFF, 0xFFFFFFFF)
    assert tuple(map(int, words)) == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    words = _philox4x32(
        np.uint64(0x299F31D0A4093822),
        np.uint64(0x85A308D3243F6A88),
        0x13198A2E,
        0x03707344,
    )
    assert tuple(map(int, words)) == (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)


def test_normals_are_repeatable_and_counter_separated() -> None:
    seed = validate_seed(123456789)
    a = standard_normals(seed, 7, 2, 6)
    np.testing.assert_array_equal(a, standard_normals(seed, 7, 2, 6))
    assert not np.array_equal(a, standard_normals(seed, 8, 2, 6))
    assert not np.array_equal(a, standard_normals(seed, 7, 3, 6))
    assert not np.array_equal(a, standard_normals(validate_seed(123456790), 7, 2, 6))


@pytest.mark.parametrize("bad_seed", [-1, 2**64, 1.5, True])
def test_invalid_seed_is_rejected(bad_seed: float | bool) -> None:
    with pytest.raises(ValueError):
        validate_seed(bad_seed)  # pyright: ignore[reportArgumentType] -- exercises runtime rejection of non-integer values.
