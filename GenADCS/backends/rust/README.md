# GenADCS Rust extensions

This package contains Rust implementations of selected GenADCS components,
exposed to Python through PyO3. Python modules import compiled extension
libraries (for example, `state._state` and `solver._solver`); the `.rs` source
files cannot be imported directly.

## Requirements

- CPython 3.15, with the project environment active
- Rust and Cargo (installable with [rustup](https://rustup.rs/))
- A C linker and the platform's standard build tools

The Rust crates use PyO3 0.30.1 (numpy crate 0.30, nalgebra 0.35). The build script invokes Cargo for each
extension crate and copies the resulting shared libraries beside their Python
packages. Run it from any working directory:

```bash
./GenADCS/backends/rust/build_extensions.sh
```

The default build uses Cargo's optimized `release` profile. For a faster,
unoptimized development build, pass `debug`:

```bash
./GenADCS/backends/rust/build_extensions.sh debug
```

The script builds the state, math helpers and frames, hardware, environment,
dynamics, configuration, solver, coupled propagator, and simulation extensions.
Cargo uses the workspace `Cargo.lock` and writes to the shared `target/`
directory under `GenADCS/backends/rust/`. The importable
libraries are copied into their corresponding package directories under
`GenADCS/backends/rust/`, named with the extension suffix of the interpreter
they were built for (`PYO3_PYTHON`, otherwise the `python` on `PATH`), for
example `_state.cpython-315-darwin.so`.

After building, run Python from the repository root so the `GenADCS` package
is importable. For example:

```bash
python -c 'from GenADCS.backends.rust.state import State; print(State)'
```

If an import fails with `ModuleNotFoundError` for a name beginning with `_`,
build the extensions again with the script above. Compilation errors are
reported by Cargo; check that the Rust toolchain and native linker are
installed and available on `PATH`.

## Developing one extension

In a crate with a local `pyproject.toml`, run `maturin develop --locked`
from that directory in an activated development environment. These
manifests share the Rust workspace version. The full backend and CI use
the build script above. See the
[dependency and version guide](../../../docs/source/contributing/dependencies.rst)
for the release checks.
