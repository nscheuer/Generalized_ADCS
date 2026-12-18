"""Exercise native imports even when CI has already built the extensions."""

import builtins
import runpy
from importlib.util import resolve_name
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.parametrize(
    "backend, module, source",
    [
        ("rust", "_simulate", "simulate.py"),
        ("cpp", "solver._solver", "solver/__init__.py"),
        ("cpp", "dynamics._dynamics", "dynamics/body_fixed_force_model/body_fixed.py"),
    ],
)
def test_unbuilt_backend_hint(
    monkeypatch: pytest.MonkeyPatch, backend: str, module: str, source: str
) -> None:
    root = Path(__file__).resolve().parents[3] / "backends"
    package = f"GenADCS.backends.{backend}"
    target = f"{package}.{module}"
    path = root / backend / source
    name = f"{package}.{source.replace('/', '.')[:-3]}"
    original_import = builtins.__import__

    def import_extension() -> None:
        namespace = runpy.run_path(str(path), run_name=name)
        if backend == "rust":
            # Rust keeps the native import lazy until the simulation starts.
            namespace["simulate"](None, None, None, None, None)

    def block(
        mod: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if mod == target or (
            level
            and globals
            and globals.get("__name__") == name
            and resolve_name("." * level + mod, globals["__package__"]) == target
        ):
            raise failure
        return original_import(mod, globals, locals, fromlist, level)

    failure: ImportError = ModuleNotFoundError("missing extension", name=target)
    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(ModuleNotFoundError, match=rf"just -f build\.{backend}\.just build") as exc:
        import_extension()
    assert exc.value.name == target
    for failure in (
        ModuleNotFoundError("missing dependency", name="other"),
        ImportError("bad ABI"),
    ):
        with pytest.raises(ImportError) as caught:
            import_extension()
        assert caught.value is failure
