set shell := ["bash", "-euo", "pipefail", "-c"]

default: all

# Install the pinned test environment, then install the Python package in editable mode.
build:
    python -m pip install -r requirements.txt
    python -m pip install --no-deps -e .

test:
    NUMBA_DISABLE_JIT=1 python -m pytest -n auto GenADCS/tests

all: build test
