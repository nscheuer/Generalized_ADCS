#!/usr/bin/env bash
set -euo pipefail

rust_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile="${1:-release}"
if [[ "$profile" != debug && "$profile" != release ]]; then
    echo "Usage: $0 [debug|release]" >&2
    exit 2
fi

is_macos=false
if [[ "$(uname -s)" == Darwin ]]; then
    is_macos=true
fi

# The extensions are built for one interpreter (PYO3_PYTHON, else the python on
# PATH) and installed with its extension suffix, e.g.
# _state.cpython-312-darwin.so, as the C++ modules are. A different Python
# then fails to import them instead of loading a binary built for another ABI.
python_bin="${PYO3_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python || command -v python3 || true)"
fi
if [[ -z "$python_bin" ]]; then
    echo "No Python interpreter found; set PYO3_PYTHON" >&2
    exit 1
fi
# Build against the interpreter whose ABI tag we install.
export PYO3_PYTHON="$python_bin"
ext_suffix="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or "")')"
if [[ -z "$ext_suffix" ]]; then
    echo "Could not read EXT_SUFFIX from $python_bin" >&2
    exit 1
fi

macos_link_arg="link-arg=-Wl,-undefined,dynamic_lookup"
if [[ "$is_macos" == true ]]; then
    # Python provides its symbols when it loads an extension module, so the
    # macOS link must allow undefined symbols. Cargo reads rustflags from one
    # source only: CARGO_ENCODED_RUSTFLAGS, then RUSTFLAGS, then the
    # target.<triple>.rustflags config passed below. If the caller set either
    # variable (for example RUSTFLAGS="-D warnings"), the config entry is
    # ignored, so the link argument is appended to that variable instead.
    if [[ -n "${CARGO_ENCODED_RUSTFLAGS+set}" ]]; then
        if [[ -n "$CARGO_ENCODED_RUSTFLAGS" ]]; then
            CARGO_ENCODED_RUSTFLAGS+=$'\x1f'
        fi
        CARGO_ENCODED_RUSTFLAGS+="-C"$'\x1f'"$macos_link_arg"
        export CARGO_ENCODED_RUSTFLAGS
    elif [[ -n "${RUSTFLAGS+set}" ]]; then
        export RUSTFLAGS="$RUSTFLAGS -C $macos_link_arg"
    fi
fi

packages=(
    "bias:_bias"
    "state:_state"
    "helpers/math:_helpers"
    "helpers/random:_random"
    "noise:_noise"
    "helpers/math/frames:_frames"
    "hardware/satellite_geometry:_geometry"
    "hardware/ADCS_subsystem:_subsystem"
    "hardware/OBC_subsystem:_obc_subsystem"
    "hardware/satellite:_satellite"
    "environment/atmosphere:_atmosphere"
    "environment/ephemeris:_ephemeris"
    "environment/gravity:_gravity"
    "environment/magnetic_field_model:_magnetic_field_model"
    "environment/planetary_body:_planetary_body"
    "environment/star_catalogue:_star_catalogue"
    "dynamics:_dynamics"
    "config:_config"
    "solver:_solver"
    "propagation/coupled_propagators:_coupled"
    ".:_simulate"
)

for entry in "${packages[@]}"; do
    directory="${entry%%:*}"
    module="${entry##*:}"
    package_dir="$rust_root/$directory"
    options=(build --manifest-path "$package_dir/Cargo.toml" --quiet)
    if [[ "$directory" == "." ]]; then
        # The root simulation crate is excluded from Cargo's default-members.
        options+=(--package adcs-omni-rust-simulate)
    fi
    case "$directory" in
        bias|state|helpers/math|helpers/math/frames|helpers/random|hardware/satellite_geometry|hardware/ADCS_subsystem|hardware/OBC_subsystem|hardware/satellite|environment/atmosphere|environment/ephemeris|environment/gravity|environment/magnetic_field_model|environment/planetary_body|environment/star_catalogue|dynamics|config|solver|propagation/coupled_propagators|.)
            options+=(--features python-extension)
            ;;
        noise)
            options+=(--features python-extension)
            ;;
        noise)
            options+=(--features python-extension)
            ;;
        noise)
            options+=(--features python-extension)
            ;;
    esac
    if [[ "$profile" == release ]]; then
        options+=(--release)
    fi
    if [[ "$is_macos" == true ]]; then
        # Used when neither rustflags variable is set (see above).
        options+=(--config "target.aarch64-apple-darwin.rustflags=[\"-C\", \"$macos_link_arg\"]")
        options+=(--config "target.x86_64-apple-darwin.rustflags=[\"-C\", \"$macos_link_arg\"]")
    fi
    cargo "${options[@]}"
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            built_module="$rust_root/target/$profile/${module}.dll"
            untagged_module="$package_dir/${module}.pyd"
            ;;
        Darwin*)
            built_module="$rust_root/target/$profile/lib${module}.dylib"
            untagged_module="$package_dir/${module}.so"
            ;;
        *)
            built_module="$rust_root/target/$profile/lib${module}.so"
            untagged_module="$package_dir/${module}.so"
            ;;
    esac
    installed_module="$package_dir/${module}${ext_suffix}"
    cp "$built_module" "$installed_module"
    # Earlier versions of this script installed an untagged ${module}.so, which
    # any Python imports. Remove it so only the tagged module is left.
    if [[ "$untagged_module" != "$installed_module" ]]; then
        rm -f "$untagged_module"
    fi
    echo "Built $directory/$module"
done
