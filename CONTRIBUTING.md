# Contributing to Generalized ADCS

Thank you for your interest in **Generalized ADCS**. This project is a research-grade framework for satellite attitude determination and control (ADCS), and contributions from students, researchers, and industry engineers are welcome.

## Code of Conduct

By participating in this project, you agree to follow the standards in [CODE_OF_CONDUCT.md](https://github.com/nscheuer/Generalized_ADCS/blob/main/CODE_OF_CONDUCT.md).

If you experience or witness unacceptable behavior, report it to the maintainers at **nscheuer@mit.edu**.

If this project is not currently using a conduct email, open a GitHub issue and title it `Code of Conduct report` (avoid including sensitive personal details in public reports).

## Ways to Contribute

There are many ways you can help improve the project, including:

- Developing new controllers (LQR, MPC, adaptive control, etc.)
- Adding new sensor models (star trackers, sun sensors, gyros, magnetometers)
- Implementing new estimators (EKF, UKF, Particle Filters)
- Creating new simulation scenarios or benchmark cases
- Expanding testing and validation coverage
- Improving or adding documentation
- Fixing bugs and optimizing performance
- Enhancing visualization and animation tools

## Places to Start

If you are new to the project, these are good first contributions:

- Review and improve documentation for clarity, setup, and examples
- Triage open issues (reproduce, label, and suggest scope)
- Review open pull requests for test coverage and code clarity
- Run and improve existing example scenarios in [examples](GenADCS/examples/)

## Development Setup

For all three backends, use an activated CPython 3.12 environment in the
[checkout](INSTALL.md). Run `just -f build.python.just build` to install
the pinned requirements and the editable package. Build the native
extensions in the same environment before running cross-backend tests.
See [Building native backends](INSTALL.md#building-native-backends-in-an-editable-checkout)
for prerequisites and commands.

## Testing & Documentation

For new features or significant changes, please ensure that:

- Relevant tests are added or updated
- Existing tests pass locally before opening a pull request
- Sphinx documentation builds without errors
- User-facing behavior changes are documented

Helpful guides:

- [Formatting, lint and the optional commit hook](docs/source/contributing/quality.rst)
- [Sphinx Documentation](https://nscheuer.github.io/Generalized_ADCS/contributing/documentation.html)
- [Tests](https://nscheuer.github.io/Generalized_ADCS/contributing/index.html#tests)

### Compiled sensor layouts and OBC codes

Edit `tools/runtime_spec.json` when adding a sensor kind, OBC condition,
FDIR monitor, or magnetic model code. Keep existing numeric IDs stable.
The sensor order also selects the C++ variant alternative. The measurement
width is the recorded width, so a star tracker has four components even
though its small-angle noise has three.

Run `python tools/generate_runtime_spec.py` and commit its outputs with the
specification. Check them with `python tools/generate_runtime_spec.py --check`.
The Earth constants, including the WGS 84 equatorial radius, are in the
`earth` table of the specification. `GenADCS/backends/shared/earth_constants.py`
re-exports the generated values. State offsets refer to the
integrator state. They do not describe estimator covariance columns.

The specification also holds the controller, goal and estimator kinds and the
atmosphere model codes. See the
[code layout](docs/source/contributing/code_layout.md) and the checklists
linked from it for every file a new built-in type touches.

### External reference checks

With the C++ and Rust extensions built, run the same required references as the
integration jobs with

```sh
python -m pip install -e '.[dev,test-oracles]'
GENADCS_REQUIRE_ORACLES=1 NUMBA_DISABLE_JIT=1 python -m pytest GenADCS/tests/conformance
```

The `test-oracles` extra supplies Vallado's SGP4 verification files and Skyfield
for the attitude and targeting references, jplephem for DE421 solar, lunar and
star tracker checks, and chaosmagpy for live CHAOS-8.7 comparisons. These tests
use packaged data. Missing reference packages skip the affected checks in a
local run unless `GENADCS_REQUIRE_ORACLES=1` is set, as it is in CI.

The Ubuntu `compiled` job in [ci-integration.yml](.github/workflows/ci-integration.yml)
also runs a single-process JIT subset covering the Python simulation-loop smoke
tests, frame conversions, lunisolar acceleration, attitude MEKF and orbit EKF
updates, Vallado propagation, CHAOS-8.7, DE421 tables and Skyfield target
positions. The full conformance and differential suites run with JIT disabled on
all three operating systems.

## License Terms for Contributions

By submitting code, documentation, or other contributions to this repository, you agree that your contribution is provided under the same license as the project: the MIT License (see [LICENSE](https://github.com/nscheuer/Generalized_ADCS/blob/main/LICENSE)).

## Becoming a Maintainer

Long-term contributors may be invited to become maintainers based on:

- Consistent, high-quality contributions over time
- Constructive and respectful code reviews
- Reliability in triaging issues and supporting releases
- Alignment with project scope and standards

Maintainer access is granted at the discretion of existing maintainers.

### Thank you for your contributions!