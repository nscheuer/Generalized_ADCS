"""Check each public wrapper before it converts a seed or prepares hardware."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.shared.preparation import run_options


@pytest.mark.parametrize("module", ["python", "cpp", "rust"])
@pytest.mark.parametrize("entry", ["simulate", "simulate_constellation"])
@pytest.mark.parametrize("seed", [-1, 2**64, True, np.bool_(True), 0.5])
def test_entry_checks_backend_then_seed_before_hardware(
    module: str, entry: str, seed: object
) -> None:
    run = getattr(import_module(f"GenADCS.backends.{module}.{entry}"), entry)
    args = (None, None, None, None, None)
    with pytest.raises(ValueError, match="unknown backend"):
        run(*args, backend="absent", seed=seed)
    with pytest.raises(ValueError, match="seed must be an unsigned 64-bit integer"):
        run(*args, seed=seed)


@pytest.mark.parametrize("module", ["python", "cpp", "rust"])
@pytest.mark.parametrize(
    ("entry", "argument"),
    [
        ("simulate", "estimator_models"),
        ("simulate_constellation", "estimator_models"),
        ("simulate_constellation", "model_satellites"),
    ],
)
def test_invalid_options_leave_model_iterators_untouched(
    module: str, entry: str, argument: str
) -> None:
    run = getattr(import_module(f"GenADCS.backends.{module}.{entry}"), entry)
    args = (None, None, None, None, None)
    first = (object(), None) if entry == "simulate" else None
    items = iter([first])
    with pytest.raises(ValueError, match="unknown backend"):
        run(*args, backend="absent", seed=-1, **{argument: items})
    if module != "python":
        with pytest.raises(ValueError, match="expected .* backend"):
            run(*args, backend="Python", seed=-1, **{argument: items})
    # The Python entry point can also dispatch to a native backend.
    backend = "Rust" if module == "rust" else "C"
    with pytest.raises(ValueError, match="seed must be an unsigned 64-bit integer"):
        run(*args, backend=backend, seed=-1, **{argument: items})
    assert next(items) is first


@pytest.mark.parametrize("seed", [0, np.int64(7), 2**63, np.uint64(2**64 - 1)])
def test_valid_seed_keeps_all_64_bits(seed: int | np.int64 | np.uint64) -> None:
    opts = run_options("cpp", seed, "C")
    assert opts.backend == "C"
    assert type(opts.seed) is int
    assert opts.seed == int(seed)
