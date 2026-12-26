#!/usr/bin/env bash
# Create one virtual environment per benchmarked tool under .bench/ and build
# the Generalized ADCS 3.0 Python, C++ and Rust backends with the project's own
# just recipes. Run from the repository root:
#
#     bash benchmarks/setup.sh
#     bash benchmarks/setup.sh genadcs3-python basilisk
#
# Needs: python3 (3.15) with venv, git, and for the 3.0 native backends the
# toolchain the build recipes expect:
#     sudo apt install clang ninja-build libeigen3-dev sccache
#     rustup (cargo), cargo install just
# Basilisk and Orekit install from pip wheels; Orekit's Java runtime comes from
# the jdk4py wheel, so no system Java is needed. Not every Basilisk/Orekit
# wheel covers CPython 3.15 yet; install the tool from source first if pip
# reports no matching wheel for this interpreter.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    set -- genadcs3-python genadcs3-cpp genadcs3-rust genadcs2 basilisk orekit
fi
for key in "$@"; do
    case "$key" in
        genadcs3-python|genadcs3-cpp|genadcs3-rust|genadcs2|basilisk|orekit) ;;
        *) echo "unknown benchmark tool: $key" >&2; exit 2 ;;
    esac
done

selected() {
    local wanted=$1
    shift
    local key
    for key in "$@"; do
        if [[ "$key" == "$wanted" ]]; then return 0; fi
    done
    return 1
}

require_tools() {
    local tool
    for tool in "$@"; do
        command -v "$tool" >/dev/null || { echo "missing: $tool (see the header of this script)" >&2; exit 1; }
    done
}

require_tools git python3
cd "$(git rev-parse --show-toplevel)"
BENCH=.bench
mkdir -p "$BENCH"

new_venv() {
    local name=$1
    if [[ ! -x "$BENCH/$name/bin/python" ]]; then
        python3 -m venv "$BENCH/$name"
        "$BENCH/$name/bin/python" -m pip install -q --upgrade pip
    fi
}

if selected genadcs3-python "$@" || selected genadcs3-cpp "$@" || selected genadcs3-rust "$@"; then
    echo "==> Generalized ADCS 3.0"
    require_tools just
    new_venv genadcs3
    (
        source "$BENCH/genadcs3/bin/activate"
        just -f build.python.just build
        # The Python recipe installs CMake in this environment.
        if selected genadcs3-cpp "$@"; then
            require_tools ninja sccache cmake
            just -f build.cpp.just build
        fi
        if selected genadcs3-rust "$@"; then
            require_tools cargo sccache
            just -f build.rust.just build
        fi
    )
fi

if selected genadcs2 "$@"; then
    echo "==> Generalized ADCS 2.x (PyPI release)"
    new_venv adcs2
    "$BENCH/adcs2/bin/pip" install -q "generalized-adcs==0.2.2"
fi

if selected basilisk "$@"; then
    echo "==> Basilisk"
    new_venv basilisk
    "$BENCH/basilisk/bin/pip" install -q "bsk==2.12.2"
fi

if selected orekit "$@"; then
    echo "==> Orekit"
    new_venv orekit
    "$BENCH/orekit/bin/pip" install -q "orekit-jpype==13.1.9" jdk4py numpy
fi

echo
echo "Run the selected tools with python3 benchmarks/run_all.py --only $*"
