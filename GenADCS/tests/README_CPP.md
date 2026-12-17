# C++ tests

**Build.** From the repository root, activate the environment with `source venv/bin/activate`, then run `cmake -S GenADCS/backends/cpp -B build/cpp -DBUILD_TESTING=ON` and `cmake --build build/cpp -j2`. CMake treats compiler warnings as errors by default.

**Run tests.** Run `ctest --test-dir build/cpp --output-on-failure` from the repository root after the build completes.

For the Ninja workflow, run `just --justfile build.cpp.just build` followed by
`just --justfile build.cpp.just test`. Both commands use
`build/genadcs_cpp_ninja`. The equivalent direct test command is
`ctest --test-dir build/genadcs_cpp_ninja --output-on-failure`.
