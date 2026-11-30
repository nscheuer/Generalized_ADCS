# Install on Windows

These steps follow the [Local Build guide](source/local_build.rst) using a
native Windows toolchain. Python 3.10 or newer is required. The first native
build can take several minutes.

## Prerequisites

Install Git, Python 3.10+, Visual Studio Build Tools with the C++ workload,
CMake, Ninja, and Rust using rustup. Eigen is fetched by the project's CMake
configuration when it is not installed.

In PowerShell, clone the repository and install Python plus build dependencies:

```powershell
git clone https://github.com/nscheuer/Generalized_ADCS.git
cd Generalized_ADCS
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[docs]' cmake ninja pybind11
```

## C++

Run in Developer PowerShell for Visual Studio with the virtual environment
active:

```powershell
.\.venv\Scripts\Activate.ps1
cmake -S GenADCS/backends/cpp -B build/genadcs_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$((Get-Command python).Source)"
cmake --build build/genadcs_cpp --parallel
```

## Rust

Run in Git Bash from the repository root. Activate the venv there first; Git
Bash provides the shell used by the extension build script.

```bash
source .venv/Scripts/activate
export PYO3_PYTHON="$(command -v python)"
bash GenADCS/backends/rust/build_extensions.sh
cargo build --manifest-path GenADCS/backends/rust/Cargo.toml --workspace
```

## Python

In PowerShell, with the virtual environment active:

```powershell
.\.venv\Scripts\Activate.ps1
python GenADCS/examples/quickstart.py
```

## Build and view the documentation

In PowerShell, with the virtual environment active:

```powershell
.\.venv\Scripts\Activate.ps1
sphinx-build -W -b html docs/source _site
python -m http.server 8000 -d _site
```

Open <http://localhost:8000> and stop the server with Ctrl+C.
