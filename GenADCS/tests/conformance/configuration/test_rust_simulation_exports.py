"""Importing a submodule must not replace the corresponding Rust entry point."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ("package", "single", "constellation"))
def test_rust_simulation_import_order(first: str) -> None:
    # Start fresh for every order. Other tests can import the wrappers during collection.
    script = """
import sys

if sys.argv[1] == "single":
    from GenADCS.backends.rust.simulate import simulate
elif sys.argv[1] == "constellation":
    from GenADCS.backends.rust.simulate_constellation import simulate_constellation

from GenADCS.backends import rust
from GenADCS.backends.rust import simulate as single, simulate_constellation as fleet
from GenADCS.backends.rust.simulate import simulate
from GenADCS.backends.rust.simulate_constellation import simulate_constellation

assert callable(single) and single is simulate is rust.simulate
assert callable(fleet) and fleet is simulate_constellation is rust.simulate_constellation
assert rust.simulate_mc.keywords["backend"] == "Rust"
assert "GenADCS.backends.rust._simulate" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, first], check=True)
