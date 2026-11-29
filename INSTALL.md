# Installing Generalized ADCS 3.0

Generalized ADCS 3.0 builds from source and needs Python 3.10 or newer.

## Python backend

```bash
git clone https://github.com/nscheuer/Generalized_ADCS.git
cd Generalized_ADCS
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

python GenADCS/examples/quickstart.py
```

## C++ and Rust backends (optional)

Both build with [`just`](https://github.com/casey/just) recipes from the same activated environment. CMake and pybind11 come from `requirements.txt`.

```bash
just -f build.cpp.just build    # needs a C++17 compiler, Ninja, sccache and Eigen
just -f build.rust.just build   # needs Cargo (rustup) and sccache
```

## Choosing a backend

Every backend has the same module layout under `GenADCS.backends.<backend>`, so a simulation moves between them by changing the import path. [`GenADCS/examples/quickstart.py`](GenADCS/examples/quickstart.py) shows this: set `backend` to `"python"`, `"cpp"` or `"rust"`. Controllers, pointing goals and mission logic are currently in the Python backend only.

## Tests

```bash
just -f build.python.just test
just -f build.cpp.just test
just -f build.rust.just test
```

## Generalized ADCS 2.x

The 2.x `ADCS` package is on PyPI as [`generalized-adcs`](https://pypi.org/project/generalized-adcs/). Its installation guide is in the [documentation](https://nscheuer.github.io/Generalized_ADCS/installation/index.html).
