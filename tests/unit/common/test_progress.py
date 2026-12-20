from pathlib import Path

from audio_tool.common.models import TrackKind
from audio_tool.common.progress import FileResult, SavedResult, Ui


def _result(name, status="ok", message=""):
    return FileResult(
        Path(name), status, "ja", {TrackKind.NATIVE: "lrc", TrackKind.EN: "generated"}, 12, 3, message
    )


def test_summary_table_columns(capsys):
    Ui(quiet=False).summary([_result("a.mp3"), _result("b.mp3", "failed", "audio: boom")], 65.0)
    out = capsys.readouterr().out
    for column in ("File", "Lang", "Sources", "Captions", "Flags", "Status"):
        assert column in out
    assert "a.mp3" in out and "b.mp3" in out
    assert "ok" in out and "failed" in out
    assert "1m 05s" in out


def test_summary_is_shown_even_when_quiet(capsys):
    Ui(quiet=True).summary([_result("a.mp3")], 3.0)
    assert "a.mp3" in capsys.readouterr().out


def test_quiet_hides_bars_keeps_warnings(capsys):
    ui = Ui(quiet=True)
    media = Path("a.mp3")
    ui.file_start(media, 1, 2)
    ui.stage(media, "native")
    ui.progress(media, 5.0, 10.0)
    ui.warn("careful")
    ui.file_finish(_result("a.mp3"))
    ui.close()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "careful" in captured.err
    assert "file 1/2" not in captured.err
    assert "transcribe" not in captured.err


def test_batch_header_and_stage_lines(capsys):
    ui = Ui(quiet=False)
    media = Path("a.mp3")
    ui.file_start(media, 2, 3)
    ui.stage(media, "audio")
    ui.stage(media, "native")
    ui.progress(media, 5.0, 10.0)
    ui.progress(media, 10.0, 10.0)
    ui.stage(media, "english")
    ui.progress(media, 1, 2)
    ui.warn("heads up [not markup]")
    ui.file_finish(_result("a.mp3"))
    ui.close()
    err = capsys.readouterr().err
    assert "file 2/3" in err and "a.mp3" in err
    assert "extract audio" in err
    assert "transcribe" in err
    assert "translate" in err
    assert "heads up [not markup]" in err


def test_single_file_has_no_batch_header(capsys):
    ui = Ui(quiet=False)
    media = Path("a.mp3")
    ui.file_start(media, 1, 1)
    ui.file_finish(_result("a.mp3"))
    ui.close()
    assert "file 1/1" not in capsys.readouterr().err


def test_ui_satisfies_pipeline_protocol():
    ui = Ui(quiet=True)
    for name in ("file_start", "stage", "progress", "file_finish", "warn"):
        assert callable(getattr(ui, name))


def test_live_tasks_stay_bounded_across_many_files():
    ui = Ui(quiet=False)
    seen = []
    medias = [Path(f"f{i}.mp3") for i in range(12)]
    for i, m in enumerate(medias, start=1):  # file by file
        ui.file_start(m, i, len(medias))
        for stage in ("prepare", "audio", "native", "english"):
            ui.stage(m, stage)
            seen.append(len(ui._progress.tasks))
        ui.file_finish(_result(m.name))
    ui.close()
    assert max(seen) <= 1


def test_live_tasks_stay_bounded_in_phased_order():
    ui = Ui(quiet=False)
    seen = []
    medias = [Path(f"f{i}.mp3") for i in range(12)]
    for i, m in enumerate(medias, start=1):  # phased: all first stages, then later stages
        ui.file_start(m, i, len(medias))
        for stage in ("prepare", "audio", "native", "roman"):
            ui.stage(m, stage)
            seen.append(len(ui._progress.tasks))
    for m in medias:
        ui.stage(m, "english")
        seen.append(len(ui._progress.tasks))
    for m in medias:
        ui.file_finish(_result(m.name))
    ui.close()
    assert max(seen) <= 1


def test_finished_stages_leave_a_done_line(capsys):
    ui = Ui(quiet=False)
    m = Path("a.mp3")
    ui.file_start(m, 1, 1)
    ui.stage(m, "audio")
    ui.stage(m, "native")
    ui.close()
    err = capsys.readouterr().err
    assert "done: extract audio" in err and "done: transcribe / align" in err


def test_summary_survives_a_cp1252_stdout(monkeypatch):
    import io
    import sys

    from audio_tool import cli

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", newline="")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict"))
    cli._make_streams_safe()
    Ui(quiet=False).summary([_result("宇多田.mp3")], 1.0)
    sys.stdout.flush()
    assert b"mp3" in raw.getvalue()


def test_saved_summary(capsys):
    folder = Path("out")
    results = [
        SavedResult(Path("宇多田 [live].mp3"), "ok", [folder / "宇多田 [live].vocals.wav", folder / "x.music.wav"]),
        SavedResult(Path("b.mp3"), "skipped", [], "use --overwrite"),
        SavedResult(Path("c.mp3"), "failed", [], "c.mp3: boom"),
    ]
    Ui(quiet=True).saved_summary(results, 65.0)
    out = capsys.readouterr().out
    for text in ("File", "Written", "Status", "宇多田 [live].mp3", "x.music.wav", "b.mp3", "c.mp3", "skipped", "failed"):
        assert text in out
    assert "3 file(s): 1 ok, 1 skipped, 1 failed. Total time 1m 05s." in out


def test_speaker_stages_have_labels(capsys):
    ui = Ui(quiet=False)
    ui.file_start(Path("a.mp3"), 1, 1)
    ui.stage(Path("a.mp3"), "speakers")
    ui.stage(Path("a.mp3"), "speech")
    ui.close()
    err = capsys.readouterr().err
    assert "done: find speakers" in err and "done: transcribe speakers" in err


def test_save_stage_has_a_label(capsys):
    ui = Ui(quiet=False)
    ui.file_start(Path("a.mp3"), 1, 1)
    ui.stage(Path("a.mp3"), "save")
    ui.close()
    assert "done: save files" in capsys.readouterr().err


def test_saved_summary_ends_with_the_note(capsys):
    Ui(quiet=True).saved_summary([SavedResult(Path("b.mp3"), "ok", [])], 5.0, "Ran on the NVIDIA card.")
    assert "Total time 5s. Ran on the NVIDIA card.\n" in capsys.readouterr().out
