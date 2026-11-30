# Install on macOS

These steps follow the [Local Build guide](source/local_build.rst). Python
3.10 or newer is required; use a Python installation separate from the system
Python. The first native build can take several minutes.

## Prerequisites

Install Xcode Command Line Tools and Homebrew, then install the native tools:

```bash
xcode-select --install
brew install eigen rust cmake ninja
```

Clone the repository and install the Python package and build dependencies:

```bash
git clone https://github.com/nscheuer/Generalized_ADCS.git
cd Generalized_ADCS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[docs]' pybind11
```

## C++

```bash
cmake -S GenADCS/backends/cpp -B build/genadcs_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build/genadcs_cpp --parallel
```

## Rust

```bash
PYO3_PYTHON="$(command -v python)" bash GenADCS/backends/rust/build_extensions.sh
cargo build --manifest-path GenADCS/backends/rust/Cargo.toml --workspace
```

## Python

The editable install above installs the Python backend. Run the quickstart to
check it:

```bash
python GenADCS/examples/quickstart.py
```

## Build and view the documentation

```bash
sphinx-build -W -b html docs/source _site
python -m http.server 8000 -d _site
```

Open <http://localhost:8000> and stop the server with Ctrl+C.
