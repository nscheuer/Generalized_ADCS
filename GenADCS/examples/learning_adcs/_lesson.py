"""Shared command line and output helpers for the Learning ADCS lesson scripts.

Every lesson script accepts the same options::

    python GenADCS/examples/learning_adcs/<unit>/<lesson>.py [--backend Python|C|Rust]
        [--save DIR] [--video] [--show]

``--save DIR``
    Save the lesson's figures as PNG files, and its 3-D replays as ``.vizlog``
    folders, in ``DIR``.
``--video``
    Also render each replay to a looping GIF with the offline renderer (needs
    the viewer: ``python -m GenADCS.backends.shared.viewer install-viewer``, and ffmpeg).
``--show``
    Open the figures in a window. Without it, plots are drawn off-screen, so the
    scripts run headless and in CI.

The lesson code itself never depends on these options: it builds a model, calls
``simulate()``, and hands figures and results to :class:`Lesson`.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Iterable, Optional

BACKENDS = ("Python", "C", "Rust")

# NASA models for the videos (``python -m GenADCS.backends.shared.viewer.assets.spacecraft``),
# with the quarter turns that line each one up with the lessons' body axes.
MODEL_CUBE = ("cubesat_1ru", [])
MODEL_3U = ("icecube", ["x"])  # long axis along body z


def _model_for(log: Path) -> tuple:
    """A 3U model for a long body (10 x 10 x 30 cm panels), otherwise a 1U CubeSat."""
    import json

    import numpy as np

    scene = json.loads((Path(log) / "scene.json").read_text(encoding="utf-8"))
    centers = np.array([p["center_body_m"] for p in scene.get("panels", [])], dtype=float)
    if centers.size:
        extent = np.abs(centers).max(axis=0)
        if extent.max() >= 2.0 * max(extent.min(), 1e-9):
            return MODEL_3U
    return MODEL_CUBE


class Lesson:
    """Parse the common options and save a lesson's figures and replays."""

    def __init__(self, description: Optional[str] = None, argv: Optional[Iterable[str]] = None):
        parser = argparse.ArgumentParser(description=(description or "").strip().splitlines()[0] if description else None)
        from GenADCS.backends.shared.backend_names import normalize_backend

        def backend_name(name: str) -> str:
            try:
                return normalize_backend(name)
            except ValueError as error:
                raise argparse.ArgumentTypeError(str(error)) from None

        parser.add_argument("--backend", default="Python", type=backend_name, choices=BACKENDS,
                            help="simulation backend: Python, C or Rust, in any letter case (default: Python)")
        parser.add_argument("--save", type=Path, default=None, metavar="DIR", help="save figures and replays here")
        parser.add_argument("--video", action="store_true", help="render replays to looping GIFs (needs --save)")
        parser.add_argument("--show", action="store_true", help="open the figures in a window")
        args = parser.parse_args(None if argv is None else list(argv))
        if args.video and args.save is None:
            parser.error("--video needs --save DIR")

        import matplotlib

        if not args.show:
            matplotlib.use("Agg")
            warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
        self.backend: str = args.backend
        self.save_dir: Optional[Path] = args.save
        self.video: bool = args.video
        self.show: bool = args.show
        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def figure(self, fig, name: str, *, dpi: int = 150) -> Optional[Path]:
        """Save a Matplotlib figure as ``<name>.png`` when ``--save`` was given."""
        if self.save_dir is None:
            return None
        path = self.save_dir / f"{name}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"saved {path}")
        return path

    def replay(self, result, name: str, *, ephem=None, keys=None, duration_s: float = 10.0,
               t_start: Optional[float] = None, t_end: Optional[float] = None,
               overlays: Optional[dict] = None, night_vision: bool = True,
               model: Optional[str] = None, supersample: int = 2, fps: float = 30.0,
               width: int = 1280, height: int = 720, quality: str = "high") -> Optional[Path]:
        """Write ``<name>.vizlog`` for the 3-D viewer, and ``<name>.gif`` with ``--video``.

        ``keys`` is a list of :class:`~GenADCS.backends.shared.viewer.render.CameraKey`;
        the default is an orbit camera in the orbit (LVLH) frame with Earth behind the
        spacecraft. ``night_vision`` (on by default) lights the whole scene, the night
        side of Earth as well as the spacecraft, so eclipse does not look dark; pass
        ``night_vision=False`` to show the shadow.
        The video draws the spacecraft as a NASA CubeSat model: 3U for a long body,
        otherwise 1U. ``model="box"`` keeps the plain panel boxes instead.
        """
        if self.save_dir is None:
            return None
        from GenADCS.backends.shared.viewer import results_to_vizlog

        log = results_to_vizlog(result, self.save_dir / f"{name}.vizlog", ephem=ephem, overwrite=True)
        print(f"saved {log}")
        if not self.video:
            return log

        from GenADCS.backends.shared.viewer.render import CameraKey, RenderJob, render_video

        extra = {} if overlays is None else {"overlays": overlays}
        if model != "box":
            name_turns = _model_for(log) if model is None else (model, dict([MODEL_CUBE, MODEL_3U]).get(model, []))
            from GenADCS.backends.shared.viewer.assets.spacecraft import godot_model_path
            from GenADCS.backends.shared.viewer.launcher import _default_assets

            assets = _default_assets()
            if assets is not None and godot_model_path(name_turns[0], root=assets).is_file():
                extra.update(model=name_turns[0], model_turns=list(name_turns[1]))
            else:
                print(f"drawing the spacecraft as boxes; for the NASA model run "
                      f"`python -m GenADCS.backends.shared.viewer.assets.spacecraft {name_turns[0]}`")
        job = RenderJob(
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            quality=quality,
            t_start=t_start,
            t_end=t_end,
            supersample=supersample,
            night_vision=night_vision,
            keys=keys or [CameraKey(at=0.0, mode="orbit", frame="lvlh", dist_m=2.0, yaw_deg=40.0, pitch_deg=-20.0)],
            **extra,
        )
        out = self.save_dir / f"{name}.gif"
        render_video(log, job, out, codec="gif")
        print(f"saved {out}")
        return out

    def done(self) -> None:
        """Show the figures if ``--show`` was given."""
        if self.show:
            import matplotlib.pyplot as plt

            plt.show()
