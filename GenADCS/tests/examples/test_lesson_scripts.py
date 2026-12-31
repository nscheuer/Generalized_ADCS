"""Run every Learning ADCS and Learning GenADCS script on every backend.

These are slow (seconds to about a minute per script and backend), so they
carry the ``lessons`` marker, which the default ``pytest`` run excludes. Run
them with::

    python -m pytest GenADCS/tests/examples -m lessons -n auto --dist loadgroup

``--dist loadgroup`` keeps the three backends of one script on one worker, so
the cross-backend checks reuse those runs instead of repeating them. Without
it the checks still pass; they just run the scripts again.

Each run must exit with code 0, print no traceback and print no
"WARNING: ... skipping measurement" line from an estimator. A few printed
numbers are also checked, because a script can run cleanly and still be wrong
on one backend (a stale C++ build once left the C MEKF and EKF without Sun
sensor updates, and warm_start's cold start ended 53 deg off instead of 2 deg).

A backend whose extension does not import is skipped, unless
``GENADCS_LESSONS_REQUIRE_ALL_BACKENDS=1`` is set (as in CI), which turns the
skip into a failure.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "GenADCS" / "examples"
BACKENDS = ("Python", "C", "Rust")
TIMEOUT_S = 1800  # a cold Numba compile of a learning_genadcs script alone takes about 8 min

LESSON_SCRIPTS = sorted(
    path for path in (EXAMPLES / "learning_adcs").glob("*/*.py") if not path.name.startswith("_")
)
GENADCS_SCRIPTS = sorted(
    path for path in (EXAMPLES / "learning_genadcs").glob("*.py") if not path.name.startswith("_")
)
SCRIPTS = LESSON_SCRIPTS + GENADCS_SCRIPTS

TRACEBACK = re.compile(r"^Traceback \(most recent call last\)", re.MULTILINE)
SKIPPED_UPDATE = re.compile(r"WARNING:.*skipp", re.IGNORECASE)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

pytestmark = pytest.mark.lessons


def script_id(path: Path) -> str:
    return path.relative_to(EXAMPLES).with_suffix("").as_posix()


def script_path(name: str) -> Path:
    return EXAMPLES / f"{name}.py"


# --------------------------------------------------------------- running


@dataclass
class Run:
    returncode: int
    stdout: str
    stderr: str
    seconds: float

    @property
    def output(self) -> str:
        return self.stdout + "\n" + self.stderr

    def describe(self, tail: int = 40) -> str:
        lines = self.output.strip().splitlines()
        return f"exit code {self.returncode} after {self.seconds:.0f} s; last lines:\n" + "\n".join(
            lines[-tail:]
        )


_RUNS: dict[tuple[str, str], Run] = {}
_BACKEND_ERRORS: dict[str, str | None] = {}


def backend_error(backend: str) -> str | None:
    """None if the backend's simulate module imports, otherwise the error."""
    if backend not in _BACKEND_ERRORS:
        module = {"Python": "python", "C": "cpp", "Rust": "rust"}[backend]
        try:
            importlib.import_module(f"GenADCS.backends.{module}.simulate")
            _BACKEND_ERRORS[backend] = None
        except Exception as exc:  # noqa: BLE001 - an unbuilt extension raises ImportError; a broken one may raise others
            _BACKEND_ERRORS[backend] = f"{type(exc).__name__}: {exc}"
    return _BACKEND_ERRORS[backend]


def require_backend(backend: str) -> None:
    error = backend_error(backend)
    if error is None:
        return
    message = f"{backend} backend does not import ({error}); build it first"
    if os.environ.get("GENADCS_LESSONS_REQUIRE_ALL_BACKENDS") == "1":
        pytest.fail(message)
    pytest.skip(message)


def command_for(script: Path, backend: str, save_dir: Path) -> list[str]:
    if script.parent.name == "learning_genadcs":
        # These take the backend as a positional argument; only plotting.py saves files.
        args = [backend]
        if script.name == "plotting.py":
            args += ["--save", str(save_dir)]
    else:
        args = ["--backend", backend, "--save", str(save_dir)]
    return [sys.executable, str(script), *args]


def run_script(script: Path, backend: str, tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Run a script once per session and backend; later calls reuse the result."""
    key = (script_id(script), backend)
    if key not in _RUNS:
        require_backend(backend)
        work = tmp_path_factory.mktemp(f"{script.stem}_{backend}")
        env = dict(os.environ)
        env.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
        start = time.perf_counter()
        try:
            done = subprocess.run(
                command_for(script, backend, work / "out"),
                cwd=work,
                env=env,
                capture_output=True,
                check=False,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT_S,
            )
            run = Run(done.returncode, done.stdout, done.stderr, time.perf_counter() - start)
        except subprocess.TimeoutExpired as exc:

            def text(data) -> str:
                return data.decode("utf-8", "replace") if isinstance(data, bytes) else (data or "")

            run = Run(
                -1,
                text(exc.stdout),
                text(exc.stderr) + f"\ntimed out after {TIMEOUT_S} s",
                time.perf_counter() - start,
            )
        _RUNS[key] = run
    return _RUNS[key]


def group(name: str):
    """Keep every test of one script on one xdist worker (``--dist loadgroup``)."""
    return pytest.mark.xdist_group(name.replace("/", "."))


# --------------------------------------------------------------- every script runs


@pytest.mark.parametrize(
    "script, backend",
    [
        pytest.param(s, b, id=f"{script_id(s)}-{b}", marks=group(script_id(s)))
        for s in SCRIPTS
        for b in BACKENDS
    ],
)
def test_script_runs(script: Path, backend: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    run = run_script(script, backend, tmp_path_factory)
    assert run.returncode == 0, run.describe()
    assert not TRACEBACK.search(run.output), run.describe()
    skipped = [line for line in run.output.splitlines() if SKIPPED_UPDATE.search(line)]
    assert not skipped, f"{len(skipped)} skipped estimator updates, first: {skipped[0]}"


# --------------------------------------------------------------- key numbers


@dataclass(frozen=True)
class KeyNumber:
    """A number printed by a lesson, and the condition it must meet on every backend."""

    script: str
    pattern: str  # regex with one group: the number
    check: Callable[[float], bool]
    meaning: str
    # Checks that failed on a stale local C++ build (see the module docstring) and
    # pass only after a clean rebuild: rm -rf build/genadcs_cpp_ninja, then
    # just -f build.cpp.just build.
    needs_clean_cpp_build: bool = False


KEY_NUMBERS = (
    KeyNumber(
        "learning_adcs/attitude_estimation/warm_start",
        r"cold start: error .*? mean after 300 s ([-\d.]+) deg",
        lambda v: v < 5.0,
        "cold-start MEKF mean attitude error after 300 s < 5 deg",
        needs_clean_cpp_build=True,
    ),
    KeyNumber(
        "learning_adcs/attitude_estimation/warm_start",
        r"warm start: error .*? mean after 300 s ([-\d.]+) deg",
        lambda v: v < 5.0,
        "warm-start MEKF mean attitude error after 300 s < 5 deg",
    ),
    KeyNumber(
        "learning_adcs/attitude_estimation/warm_start",
        r"QUEST initial attitude error: ([-\d.]+) deg",
        lambda v: v < 10.0,
        "QUEST initial attitude error < 10 deg",
    ),
    KeyNumber(
        "learning_adcs/attitude_estimation/sensor_occlusion",
        r"sunlit before eclipse: error mean ([-\d.]+) deg",
        lambda v: v < 3.0,
        "sunlit MEKF mean attitude error < 3 deg",
        needs_clean_cpp_build=True,
    ),
    KeyNumber(
        "learning_adcs/attitude_estimation/ekf_bias_estimation",
        r"bias estimated: after 600 s attitude error mean ([-\d.]+) deg",
        lambda v: v < 3.0,
        "EKF estimating the gyro bias: mean attitude error after 600 s < 3 deg",
        needs_clean_cpp_build=True,
    ),
    KeyNumber(
        "learning_adcs/attitude_estimation/extended_kalman_filter",
        r"after 600 s: attitude error mean ([-\d.]+) deg",
        lambda v: v < 5.0,
        "EKF mean attitude error after 600 s < 5 deg",
    ),
)


def _key_params():
    for key in KEY_NUMBERS:
        for backend in BACKENDS:
            tag = "-needs-clean-cpp-build" if key.needs_clean_cpp_build and backend == "C" else ""
            yield pytest.param(
                key,
                backend,
                id=f"{key.script}-{backend}-{key.meaning}{tag}",
                marks=group(key.script),
            )


@pytest.mark.parametrize("key, backend", list(_key_params()))
def test_key_number(key: KeyNumber, backend: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    run = run_script(script_path(key.script), backend, tmp_path_factory)
    if run.returncode != 0:
        pytest.skip("the script failed; see test_script_runs")
    match = re.search(key.pattern, run.stdout)
    assert match, f"no line matches {key.pattern!r}:\n{run.stdout}"
    value = float(match.group(1))
    hint = ""
    if key.needs_clean_cpp_build and backend == "C":
        hint = " (if this fails on C, rebuild the C++ extensions from scratch: rm -rf build/genadcs_cpp_ninja)"
    assert key.check(value), f"{key.meaning}: got {value}{hint}\n{match.group(0)}"


# --------------------------------------------------------------- backends agree


@dataclass(frozen=True)
class Agreement:
    """A lesson whose printed numbers match across backends (rounded values, within rtol)."""

    script: str
    rtol: float = 0.02
    # Lines to leave out: numbers at round-off level that differ by design.
    ignore: tuple[str, ...] = ()


ROUND_OFF = r"e-1\d\b"  # lines that print round-off checks such as 5.6e-16

AGREEMENTS = (
    Agreement("learning_adcs/actuators/magnetorquers"),
    Agreement("learning_adcs/actuators/reaction_wheels", ignore=(ROUND_OFF,)),
    Agreement(
        "learning_adcs/attitude_control/earth_relative_goals", ignore=(r"largest goal rate at",)
    ),
    Agreement("learning_adcs/attitude_control/magnetorquer_only_control"),
    Agreement("learning_adcs/attitude_control/momentum_accumulation"),
    Agreement("learning_adcs/attitude_control/momentum_dumping"),
    Agreement("learning_adcs/attitude_control/pointing_goals"),
    Agreement("learning_adcs/attitude_control/reaction_wheel_pd_control"),
    Agreement("learning_adcs/attitude_control/underactuated_control"),
    Agreement("learning_adcs/attitude_dynamics/coordinate_frames", ignore=(r"\|R_BO",)),
    Agreement("learning_adcs/attitude_dynamics/dzhanibekov_effect", ignore=(r"drift",)),
    Agreement("learning_adcs/attitude_dynamics/euler_equations"),
    Agreement("learning_adcs/attitude_estimation/why_filter"),
    Agreement("learning_adcs/attitude_sensors/fine_sun_sensors"),
    Agreement("learning_adcs/attitude_sensors/magnetometers"),
    Agreement("learning_adcs/disturbance_torques/comparing_disturbance_torques"),
    Agreement("learning_adcs/disturbance_torques/drag_torque"),
    Agreement("learning_adcs/disturbance_torques/gravity_gradient_torque"),
    Agreement("learning_adcs/disturbance_torques/residual_dipole_torque"),
    Agreement("learning_adcs/disturbance_torques/srp_torque"),
    Agreement("learning_adcs/first_mission/detumbling"),
    Agreement("learning_adcs/first_mission/mission_pointing"),
    Agreement("learning_adcs/orbital_perturbations/j2_perturbation"),
    Agreement("learning_adcs/orbital_perturbations/sgp4_drag"),
    Agreement("learning_genadcs/build_satellite"),
    Agreement("learning_genadcs/quickstart"),
    Agreement("learning_genadcs/state_machines"),
    # learning_genadcs/solvers prints wall-clock times, so it is not compared.
    # Seeded lessons use the same sensor order and noise draws on all backends.
    Agreement("learning_adcs/attitude_estimation/attitude_determination"),
    Agreement("learning_adcs/attitude_estimation/ekf_bias_estimation"),
    Agreement("learning_adcs/attitude_estimation/ekf_disturbance_torque_estimation"),
    Agreement("learning_adcs/attitude_estimation/ekf_residual_dipole_estimation"),
    Agreement("learning_adcs/attitude_estimation/extended_kalman_filter"),
    Agreement("learning_adcs/attitude_estimation/sensor_occlusion"),
    Agreement("learning_adcs/attitude_estimation/warm_start"),
    Agreement("learning_adcs/attitude_sensors/gps"),
    Agreement("learning_adcs/attitude_sensors/gyroscopes"),
    Agreement("learning_adcs/attitude_sensors/sensor_bias"),
    Agreement("learning_adcs/attitude_sensors/sensor_noise"),
    Agreement("learning_adcs/attitude_sensors/star_trackers"),
    Agreement("learning_adcs/attitude_sensors/sun_sensors", ignore=(ROUND_OFF,)),
)


def printed_numbers(stdout: str, ignore: tuple[str, ...]) -> list[tuple[str, float, float]]:
    """(line, value, half a unit in the last printed digit) for every number printed."""
    out = []
    for line in stdout.splitlines():
        if line.startswith("saved ") or any(re.search(p, line) for p in ignore):
            continue
        for match in NUMBER.finditer(line):
            text = match.group(0)
            mantissa, _, exponent = text.lower().partition("e")
            decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
            half_ulp = 0.5 * 10.0 ** (-decimals) * 10.0 ** int(exponent or 0)
            out.append((line, float(text), half_ulp))
    return out


@pytest.mark.parametrize(
    "agreement", [pytest.param(a, id=a.script, marks=group(a.script)) for a in AGREEMENTS]
)
def test_backends_agree(agreement: Agreement, tmp_path_factory: pytest.TempPathFactory) -> None:
    available = [b for b in BACKENDS if backend_error(b) is None]
    if os.environ.get("GENADCS_LESSONS_REQUIRE_ALL_BACKENDS") == "1":
        for backend in BACKENDS:
            require_backend(backend)
    if len(available) < 2:
        pytest.skip("needs at least two backends")
    runs = {b: run_script(script_path(agreement.script), b, tmp_path_factory) for b in available}
    if any(run.returncode != 0 for run in runs.values()):
        pytest.skip("the script failed on a backend; see test_script_runs")
    reference_backend = available[0]
    reference = printed_numbers(runs[reference_backend].stdout, agreement.ignore)
    assert reference, "the lesson printed no numbers"
    problems: list[str] = []
    for backend in available[1:]:
        other = printed_numbers(runs[backend].stdout, agreement.ignore)
        if len(other) != len(reference):
            problems.append(
                f"{backend} printed {len(other)} numbers, {reference_backend} {len(reference)}"
            )
            continue
        for (line_a, a, ulp_a), (line_b, b, ulp_b) in zip(reference, other):
            # Printed values are rounded, so allow one unit in the last digit on top of rtol.
            if abs(a - b) > agreement.rtol * max(abs(a), abs(b)) + ulp_a + ulp_b:
                problems.append(
                    f"{reference_backend} {a} vs {backend} {b}\n  {line_a.strip()}\n  {line_b.strip()}"
                )
    assert not problems, "\n".join(problems)
