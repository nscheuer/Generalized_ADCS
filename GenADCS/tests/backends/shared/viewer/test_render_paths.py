"""Output files and metadata must survive conflicting render requests."""

import json
import subprocess
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from GenADCS.backends.shared.viewer import render


def test_cli_preserves_same_stem_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = import_module("GenADCS.backends.shared.viewer.__main__")
    job = tmp_path / "preview.json"
    job.write_text('{"fps":24}')
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    status = cli.main(["render", "absent", str(tmp_path / "preview.mp4"), "--job", str(job)])
    assert status == 2
    assert "preview.json" in capsys.readouterr().err
    assert job.read_text() == '{"fps":24}'


@pytest.mark.parametrize(
    "codec, existing",
    [
        ("none", "frames/render.json"),
        ("none", "frames/000001.png"),
        ("none", "frames"),
        ("h264", "frames.mp4"),
        ("gif", "frames.json"),
    ],
)
def test_existing_files_rejected_before_loading_log(
    tmp_path: Path, codec: str, existing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    target = tmp_path / existing
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b"saved work")
    with pytest.raises(FileExistsError, match="choose another output"):
        render.render_video(
            tmp_path / "absent", render.RenderJob(), tmp_path / "frames", codec=codec
        )
    assert target.read_bytes() == b"saved work"


def test_encoder_refuses_late_video_collision(tmp_path: Path) -> None:
    args = render.ffmpeg_command("ffmpeg", tmp_path, 30, tmp_path / "movie.mp4", "h264", 16)
    assert "-n" in args and "-y" not in args


@pytest.mark.parametrize("with_notes", [False, True])
def test_existing_png_directory_is_still_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_notes: bool
) -> None:
    pytest.importorskip("PIL")
    reader = import_module("GenADCS.backends.shared.viewer.reader")
    output = tmp_path / "existing"
    output.mkdir()
    if with_notes:
        (output / "notes.txt").write_text("keep")

    def reached_log(path: Path) -> None:
        raise RuntimeError("reached log")

    monkeypatch.setattr(reader.VizLog, "open", reached_log)
    with pytest.raises(RuntimeError, match="reached log"):
        render.render_video(tmp_path / "input", render.RenderJob(), output, codec="none")
    if with_notes:
        assert (output / "notes.txt").read_text() == "keep"
    else:
        assert list(output.iterdir()) == []


@pytest.fixture
def fake_renderer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> render.RenderJob:
    """Write one frame in place of launching the viewer."""
    image = pytest.importorskip("PIL.Image")
    reader = import_module("GenADCS.backends.shared.viewer.reader")
    binary = import_module("GenADCS.backends.shared.viewer.binary_manager")
    launcher = import_module("GenADCS.backends.shared.viewer.launcher")
    stream = import_module("GenADCS.backends.shared.viewer.stream")
    log = MagicMock(run_ids=["run"], manifest={})
    log.read.return_value = np.array([[0.0], [1.0]])
    monkeypatch.setattr(reader.VizLog, "open", MagicMock(return_value=log))
    monkeypatch.setattr(binary, "find_viewer", MagicMock(return_value=tmp_path / "viewer"))
    monkeypatch.setattr(render, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(render, "_work_dir", MagicMock(return_value=tmp_path / "work"))
    monkeypatch.setattr(launcher, "viewer_project", MagicMock(return_value=None))
    server = MagicMock()
    server.return_value.__enter__.return_value.address = ("localhost", 0)
    monkeypatch.setattr(stream, "VizServer", server)

    def launch(
        exe: Path,
        host: str,
        port: int,
        token: str,
        args: list[str],
        project: Path | None,
        assets: Path,
    ) -> MagicMock:
        raw = Path(args[args.index("--out") + 1])
        image.new("RGB", (16, 16), (12, 34, 56)).save(raw / "000000_00.png")
        (raw / "render.json").write_text("{}")
        return MagicMock(returncode=0)

    monkeypatch.setattr(launcher, "launch_viewer", launch)
    return render.RenderJob(duration_s=1, fps=1, width=16, height=16)


def test_render_keeps_previous_work_with_the_same_name(
    tmp_path: Path, fake_renderer: render.RenderJob
) -> None:
    previous = tmp_path / "work"
    previous.mkdir()
    notes = previous / "notes.txt"
    notes.write_text("keep")
    paths: list[Path] = []
    for folder in ("first", "second"):
        out = tmp_path / folder / "preview"
        result = render.render_video(
            "input", fake_renderer, out, codec="none", assets=tmp_path, keep_work=True
        )
        assert result.frames_dir == out
        assert (out / "000000.png").read_bytes().startswith(b"\x89PNG")
        paths.append(Path(result.metadata["work_dir"]))
    assert paths[0] != paths[1]
    assert notes.read_text() == "keep"
    for work in paths:
        assert (work / "raw" / "000000_00.png").read_bytes().startswith(b"\x89PNG")


def test_encoded_video_keeps_frames_and_writes_metadata(
    tmp_path: Path, fake_renderer: render.RenderJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    def encode(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "-version" in args:
            return subprocess.CompletedProcess(args, 0, stdout="test encoder\n")
        frame = Path(args[args.index("-i") + 1]).parent / "000000.png"
        with Image.open(frame) as image:
            assert image.getpixel((0, 0)) == (12, 34, 56)
        Path(args[-1]).write_bytes(b"encoded frame")
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(render.subprocess, "run", encode)
    out = tmp_path / "clip.mp4"
    result = render.render_video("input", fake_renderer, out, assets=tmp_path, keep_frames=True)
    assert result.video == out
    assert out.read_bytes() == b"encoded frame"
    assert result.frames_dir == tmp_path / "clip_frames"
    with Image.open(result.frames_dir / "000000.png") as image:
        assert image.getpixel((0, 0)) == (12, 34, 56)
    metadata = json.loads((tmp_path / "clip.json").read_text())
    assert metadata == result.metadata
    assert metadata["frames"] == 1 and metadata["ffmpeg"] == "test encoder"
    assert not list(tmp_path.glob("work_*"))


def test_new_file_appearing_during_png_render_is_preserved(
    tmp_path: Path, fake_renderer: render.RenderJob
) -> None:
    out = tmp_path / "preview"
    out.mkdir()
    target = out / "000000.png"

    def on_start(message: str) -> None:
        target.write_bytes(b"other job")

    with pytest.raises(FileExistsError):
        render.render_video(
            "input", fake_renderer, out, codec="none", assets=tmp_path, log=on_start
        )
    assert target.read_bytes() == b"other job"
    assert not (out / "render.json").exists()


@pytest.mark.parametrize("keep_work", [False, True])
@pytest.mark.parametrize("failure", ["encoder", "metadata"])
def test_render_failure_cleans_only_its_private_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_work: bool,
    failure: str,
    fake_renderer: render.RenderJob,
) -> None:
    previous = tmp_path / "work_previous"
    previous.mkdir()
    side = tmp_path / "movie.json"

    def encode(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if failure == "encoder":
            raise subprocess.CalledProcessError(1, args)
        if "-version" not in args:
            side.write_text("other run")
        return subprocess.CompletedProcess(args, 0, stdout="ffmpeg")

    monkeypatch.setattr(render.subprocess, "run", encode)
    error = subprocess.CalledProcessError if failure == "encoder" else FileExistsError
    with pytest.raises(error):
        render.render_video(
            "input", fake_renderer, tmp_path / "movie.mp4", assets=tmp_path, keep_work=keep_work
        )
    assert previous.is_dir()
    work = set(tmp_path.glob("work_*")) - {previous}
    assert len(work) == int(keep_work)
    if keep_work:
        assert (work.pop() / "raw" / "000000_00.png").read_bytes().startswith(b"\x89PNG")
    if failure == "metadata":
        assert side.read_text() == "other run"
