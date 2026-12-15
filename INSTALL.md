# Installing Generalized ADCS 0.3.0

Generalized ADCS 0.3.0 builds from source. `pip install -e .` needs Python 3.10 or newer. The Rust backend builds on Python 3.10 to 3.12 only: its `pyo3` 0.20 bindings refuse newer interpreters. The pinned environment in `requirements.txt` (docs, C++ and Rust build tooling, CI) needs Python 3.12 or newer, because its numpy, scipy and Sphinx pins declare `Requires-Python >=3.12`. CI tests Python 3.12 only.

## Python backend

```bash
git clone https://github.com/nscheuer/Generalized_ADCS.git
cd Generalized_ADCS
python3 -m venv venv && source venv/bin/activate
python -m pip install -e .

python GenADCS/examples/quickstart.py
```

The first simulation on the Python backend compiles its Numba kernels before it starts, under a progress bar labelled "Compiling Numba kernels". The compiled code is cached, so this happens once per solver configuration. Measured on an Apple M5 Pro laptop (Python 3.12, Numba 0.68): the first quickstart run took 158 s and the second 1 s.

For a pinned development/CI environment (including docs and C++ build tooling), use Python 3.12 or newer and install `requirements.txt` first:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

## C++ and Rust backends (optional)

Both build with [`just`](https://github.com/casey/just) recipes from the same activated environment. CMake and pybind11 come from `requirements.txt`.

```bash
just -f build.cpp.just build    # needs a C++17 compiler, Ninja, sccache and Eigen
just -f build.rust.just build   # needs Cargo (rustup) and sccache
```

The C++ Python extensions locate the default ephemeris, magnetic coefficients and star catalogue under the imported `GenADCS/kernels/environment` directory. Keep these data files with the package when moving a build. Standalone C++ programs still use the source tree by default. An explicit ephemeris or catalogue path takes precedence.

## Choosing a backend

Build the simulation with `from GenADCS import ...`, then pass `backend="Python"`, `backend="C"` or `backend="Rust"` to `simulate()`. The C++ and Rust backends must be built first (see above).

## Tests

```bash
just -f build.python.just test
just -f build.cpp.just test
just -f build.rust.just test
```

## Generalized ADCS 0.2.x

The 0.2.x `ADCS` package is on PyPI as [`generalized-adcs`](https://pypi.org/project/generalized-adcs/). Its installation guide is in the [0.2.2 documentation](https://nscheuer.github.io/Generalized_ADCS/v0.2.2/installation/index.html). To port 0.2.x code to 3.0, read [Migrating from 0.2.x](https://nscheuer.github.io/Generalized_ADCS/release_notes/migrating_from_0_2.html).
