# Installing Generalized ADCS 0.3.0

## One installation for all three backends

Once a release with matching wheels is published, use a CPython 3.15 virtual environment and run

```bash
python -m pip install GenADCS
```

The wheel contains the Python, C++ and Rust backends and the model data. The initial build targets Linux x86-64 (glibc 2.28+), Windows x86-64 and macOS 14+ on Apple Silicon. No native compiler is required when pip finds a matching wheel. To require a wheel and avoid a local build, add `--only-binary=GenADCS`. Development builds can be installed directly from the **Test source and wheel distributions** workflow by downloading the matching artifact, extracting the zip and passing its `.whl` path to `python -m pip install`.

If pip selects the source distribution, or when you run `python -m pip install .`, it compiles both native backends. Use CPython 3.15, a C++17 compiler and Rust 1.85 or newer with Cargo. On Windows run in an x64 Visual Studio developer shell. Build isolation installs CMake, Ninja and pybind11. Cargo fetches locked dependencies and CMake downloads checksum-pinned Eigen 3.4.0. For an existing Eigen source tree, set `GENADCS_EIGEN_SOURCE_DIR` to its root including the COPYING files. Rust's PyO3 0.30 bindings support Python 3.15 (and up to 3.16); the pinned numpy/numba/scipy wheels target 3.15.

To reproduce the release build locally, run `python -m pip install build` and `python -m build` at the checkout root. This builds a wheel from the newly generated source archive in `dist/`. CI repairs native dependencies, installs the wheel in a fresh environment, imports each extension and checks model data and a simulation on all three backends. The bundled native dependency notices live in `GenADCS/backends/native_licenses`. Eigen source is available from [the upstream release](https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz).

## Editable checkout for Python development

`pip install -e .` needs Python 3.15 and skips native compilation. CI uses Python 3.15.

```bash
git clone https://github.com/nscheuer/Generalized_ADCS.git
cd Generalized_ADCS
python3 -m venv venv && source venv/bin/activate
python -m pip install -e .

python GenADCS/examples/other/quickstart.py
```

The first simulation on the Python backend compiles its Numba kernels before it starts, under a progress bar labelled "Compiling Numba kernels". The compiled code is cached, so this happens once per solver configuration. Measured on an Apple M5 Pro laptop (Python 3.12, Numba 0.68): the first quickstart run took 158 s and the second 1 s.

For a pinned development/CI environment (including docs and C++ build tooling), use CPython 3.15 for all three backends. Install the pinned dependencies before the editable package.

h5py 3.16.0 has no cp315 wheel, so pip builds it from the sdist: install the HDF5 C library and a C compiler first (`sudo apt install libhdf5-dev` on Debian/Ubuntu, `brew install hdf5` on macOS, the HDF5 Windows binary with `HDF5_DIR` set to its root). Then:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

## Building native backends in an editable checkout

Both build with [`just`](https://github.com/casey/just) recipes from the same activated environment. CMake and pybind11 come from `requirements.txt`.

```bash
just -f build.cpp.just build    # needs a C++17 compiler, Ninja, sccache and Eigen
just -f build.rust.just build   # needs Cargo (rustup) and sccache
```

The C++ Python extensions locate the default ephemeris, magnetic coefficients and star catalogue under the imported `GenADCS/kernels/environment` directory. Keep these data files with the package when moving a build. Standalone C++ programs still use the source tree by default. An explicit ephemeris or catalogue path takes precedence.

## Choosing a backend

Build the simulation with `from GenADCS import ...`, then pass `backend="Python"`, `backend="C"` or `backend="Rust"` to `simulate()`. In an editable checkout, build the corresponding native backend before selecting it.

## Tests

```bash
just -f build.python.just test
just -f build.cpp.just test
just -f build.rust.just test
```

## Generalized ADCS 0.2.x

The 0.2.x `ADCS` package is on PyPI as [`generalized-adcs`](https://pypi.org/project/generalized-adcs/). Its installation guide is in the [0.2.2 documentation](https://nscheuer.github.io/Generalized_ADCS/v0.2.2/installation/index.html). To port 0.2.x code to 3.0, read [Migrating from 0.2.x](https://nscheuer.github.io/Generalized_ADCS/release_notes/migrating_from_0_2.html).
