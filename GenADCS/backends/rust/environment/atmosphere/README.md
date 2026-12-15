# Rust atmosphere model

This extension provides the `GenADCS.backends.python.environment.atmosphere` API in Rust. The NRLMSISE-00 numerical model is supplied by the pure Rust `nrlmsise00` crate (MIT licensed). This package owns the PyO3 bindings, inertial/geodetic input conversion, and ADCS defaults. The model crate reports bit-for-bit agreement with the reference C implementation for its `f64` path. The tables and numerical routines compile to native Rust code.

For inertial positions, `native_density_with` in `native.rs` uses `native_calendar` for UTC, `magnetic_native::native_rotation` for the Earth rotation matrix, and `native_geodetic` for latitude, longitude and altitude.

Build the extension from this directory with `maturin develop` or `cargo check`.
