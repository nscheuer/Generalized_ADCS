"""Output files and metadata must survive conflicting render requests."""

import subprocess
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from GenADCS.backends.shared.viewer import render


def test_cli_preserves_same_stem_job(tmp_path, capsys, monkeypatch):
    cli = import_module("GenADCS.backends.shared.viewer.__main__")
    job = tmp_path / "preview.json"
    job.write_text('{"fps":24}')
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    status = cli.main(["render", "absent", str(tmp_path / "preview.mp4"), "--job", str(job)])
    assert status == 2
    assert "preview.json" in capsys.readouterr().err
    assert job.read_text() == '{"fps":24}'


@pytest.mark.parametrize("codec, existing", [
    ("none", "frames/render.json"),
    ("none", "frames/000001.png"),
    ("none", "frames"),
    ("h264", "frames.mp4"),
    ("gif", "frames.json"),
])
def test_existing_files_rejected_before_loading_log(tmp_path, codec, existing, monkeypatch):
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    target = tmp_path / existing
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b"saved work")
    with pytest.raises(FileExistsError, match="choose another output"):
        render.render_video(tmp_path / "absent", render.RenderJob(), tmp_path / "frames", codec=codec)
    assert target.read_bytes() == b"saved work"


def test_encoder_refuses_late_video_collision(tmp_path):
    args = render.ffmpeg_command("ffmpeg", tmp_path, 30, tmp_path / "movie.mp4", "h264", 16)
    assert "-n" in args and "-y" not in args


@pytest.mark.parametrize("with_notes", [False, True])
def test_existing_png_directory_is_still_usable(tmp_path, monkeypatch, with_notes):
    pytest.importorskip("PIL")
    reader = import_module("GenADCS.backends.shared.viewer.reader")
    output = tmp_path / "existing"
    output.mkdir()
    if with_notes:
        (output / "notes.txt").write_text("keep")

    def reached_log(path):
        raise RuntimeError("reached log")

    monkeypatch.setattr(reader.VizLog, "open", reached_log)
    with pytest.raises(RuntimeError, match="reached log"):
        render.render_video(tmp_path / "input", render.RenderJob(), output, codec="none")
    if with_notes:
        assert (output / "notes.txt").read_text() == "keep"
    else:
        assert list(output.iterdir()) == []


@pytest.mark.parametrize("keep_work", [False, True])
@pytest.mark.parametrize("failure", ["encoder", "metadata"])
def test_render_failure_cleans_only_its_private_directory(tmp_path, monkeypatch, keep_work, failure):
    pytest.importorskip("PIL")
    reader = import_module("GenADCS.backends.shared.viewer.reader")
    binary = import_module("GenADCS.backends.shared.viewer.binary_manager")
    launcher = import_module("GenADCS.backends.shared.viewer.launcher")
    stream = import_module("GenADCS.backends.shared.viewer.stream")
    log = MagicMock(run_ids=["run"], manifest={})
    log.read.return_value = np.array([[0.0], [1.0]])
    monkeypatch.setattr(reader.VizLog, "open", lambda path: log)
    monkeypatch.setattr(binary, "find_viewer", lambda path: tmp_path / "viewer")
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_work_dir", lambda exe, name: tmp_path / "work")
    monkeypatch.setattr(launcher, "viewer_project", lambda *args: None)
    server = MagicMock()
    server.return_value.__enter__.return_value.address = ("localhost", 0)
    monkeypatch.setattr(stream, "VizServer", server)
    previous = tmp_path / "work_previous"
    previous.mkdir()
    side = tmp_path / "movie.json"

    def launch(exe, host, port, token, args, project, assets):
        raw = Path(args[args.index("--out") + 1])
        (raw / "000000_00.png").write_bytes(b"frame")
        (raw / "render.json").write_text("{}")
        return MagicMock(returncode=0)

    def encode(args, **kwargs):
        if failure == "encoder":
            raise subprocess.CalledProcessError(1, args)
        if "-version" not in args:
            side.write_text("other run")
        return subprocess.CompletedProcess(args, 0, stdout="ffmpeg")

    monkeypatch.setattr(launcher, "launch_viewer", launch)
    monkeypatch.setattr(render.subprocess, "run", encode)
    error = subprocess.CalledProcessError if failure == "encoder" else FileExistsError
    with pytest.raises(error):
        render.render_video("input", render.RenderJob(duration_s=1, fps=1), tmp_path / "movie.mp4",
                            assets=tmp_path, keep_work=keep_work)
    assert previous.is_dir()
    work = set(tmp_path.glob("work_*")) - {previous}
    assert len(work) == int(keep_work)
    if keep_work:
        assert (work.pop() / "raw" / "000000_00.png").read_bytes() == b"frame"
    if failure == "metadata":
        assert side.read_text() == "other run"
