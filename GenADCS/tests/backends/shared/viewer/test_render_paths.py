"""Output files and metadata must survive conflicting render requests."""

from importlib import import_module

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
