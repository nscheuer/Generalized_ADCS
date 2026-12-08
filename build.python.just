set shell := ["bash", "-euo", "pipefail", "-c"]

default: all

# Install the pinned test environment, then install the Python package in editable mode.
build:
    python -m pip install -r requirements.txt
    python -m pip install --no-deps -e .

# Run the Python backend suite; native binding suites are run after building their backend.
# Cap xdist workers and group by file to avoid concurrent Numba JIT memory spikes on high-core hosts.
test:
    workers="${PYTEST_WORKERS:-$(getconf _NPROCESSORS_ONLN | awk '{print ($1 > 4) ? 4 : $1}')}"; python -m pytest -n "$workers" --dist loadfile GenADCS/tests

all: build test
