"""Regenerate the Learning ADCS animations, looping GIFs (and optionally figures), for the docs.

Runs every lesson script in ``GenADCS/examples/learning_adcs/<unit>/`` with
``--save <work>/<unit> --video`` and copies the results into
``docs/source/_static/learning_adcs/<unit>/``. Scripts run one at a time.

Usage, from the repository root::

    python docs/learning_figures.py                    # every lesson: videos only
    python docs/learning_figures.py drag_torque gps    # only these lessons
    python docs/learning_figures.py --figures          # also replace the PNG figures
    python docs/learning_figures.py --no-video         # figures only (with --figures)

Videos need the 3-D viewer (``python -m GenADCS.backends.shared.viewer
install-viewer``) and ffmpeg (on PATH, or ``pip install imageio-ffmpeg``).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LESSONS = REPO / "GenADCS" / "examples" / "learning_adcs"
STATIC = REPO / "docs" / "source" / "_static" / "learning_adcs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lessons", nargs="*", help="lesson names (script stems) to run; default: all")
    parser.add_argument("--figures", action="store_true", help="also copy the PNG figures")
    parser.add_argument("--no-video", action="store_true", help="skip rendering videos")
    parser.add_argument("--work", type=Path, default=None, help="working folder (default: a temporary folder)")
    args = parser.parse_args()

    scripts = sorted(p for p in LESSONS.glob("*/*.py") if not p.name.startswith("_"))
    if args.lessons:
        known = {p.stem for p in scripts}
        unknown = sorted(set(args.lessons) - known)
        if unknown:
            sys.exit(f"unknown lesson(s): {', '.join(unknown)}")
        scripts = [p for p in scripts if p.stem in args.lessons]

    work = args.work or Path(tempfile.mkdtemp(prefix="learning_figures_"))
    failures = []
    for script in scripts:
        unit = script.parent.name
        out = work / unit
        command = [sys.executable, str(script), "--save", str(out)] + ([] if args.no_video else ["--video"])
        print(f"== {unit}/{script.name}", flush=True)
        start = time.perf_counter()
        result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if result.returncode != 0:
            failures.append(script)
            print(f"   FAILED after {elapsed:.0f} s:\n" + "\n".join(result.stderr.strip().splitlines()[-8:]), flush=True)
            continue
        target = STATIC / unit
        target.mkdir(parents=True, exist_ok=True)
        patterns = ([] if args.no_video else ["*.gif"]) + (["*.png"] if args.figures else [])
        copied = []
        for pattern in patterns:
            for produced in sorted(out.glob(pattern)):
                shutil.copy2(produced, target / produced.name)
                copied.append(produced.name)
        print(f"   ok in {elapsed:.0f} s: {', '.join(copied) or 'nothing to copy'}", flush=True)

    print(f"\n{len(scripts) - len(failures)} of {len(scripts)} lessons ok; work folder {work}")
    for script in failures:
        print(f"   failed: {script.relative_to(REPO)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
