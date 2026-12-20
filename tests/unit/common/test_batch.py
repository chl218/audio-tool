import os
from pathlib import Path

import pytest

from audio_tool.common import batch
from audio_tool.common.batch import finished_file, run_batch, run_group_batch
from fakes import FakeUi

VOCALS_AND_MUSIC = lambda m: [f"{m.stem}.vocals.wav", f"{m.stem}.music.wav"]  # noqa: E731


def _files(tmp_path, *names):
    for name in names:
        (tmp_path / name).write_bytes(f"old {name}".encode())
    return [tmp_path / name for name in names]


class Work:
    """Writes every target it is given, and remembers the calls."""

    def __init__(self, crash_on=(), message=""):
        self.calls = []
        self.crash_on, self.message = crash_on, message

    def __call__(self, media, targets):
        self.calls.append((media.name, [t.name for t in targets]))
        if media.name in self.crash_on:
            raise RuntimeError(f"{media.name}: boom")
        for t in targets:
            with finished_file(t) as part:
                part.write_bytes(b"new")
        return self.message


def _run(inputs, work, out=None, overwrite=False, ui=None):
    return run_batch(inputs, out=out, overwrite=overwrite, names=VOCALS_AND_MUSIC, work=work, ui=ui or FakeUi())


# ------------------------------------------------------------------ finished_file


def test_finished_file_appears_only_when_complete(tmp_path):
    target = tmp_path / "a.wav"
    with finished_file(target) as part:
        part.write_bytes(b"new")
        assert part.parent == tmp_path and part.name == ".a.wav.part"
        assert not target.exists()
    assert target.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"]


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupted_write_keeps_the_old_file(tmp_path, error):
    [target] = _files(tmp_path, "a.wav")
    with pytest.raises(error), finished_file(target) as part:
        part.write_bytes(b"half")
        raise error
    assert target.read_bytes() == b"old a.wav"
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"]


# ------------------------------------------------------------------ run_batch


def test_both_files_are_written_and_reported(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    ui = FakeUi()
    [res] = _run([song], Work(message="turned down 1.0 dB"), ui=ui)
    assert (res.media, res.status, res.message) == (song, "ok", "turned down 1.0 dB")
    assert [p.name for p in res.written] == ["song.vocals.wav", "song.music.wav"]
    assert ui.finished == [res]


def test_existing_outputs_are_skipped(tmp_path):
    song, *_ = _files(tmp_path, "song.mp3", "song.vocals.wav", "song.music.wav")
    work = Work()
    [res] = _run([song], work)
    assert res.status == "skipped" and res.written == [] and work.calls == []
    for part in ("song.vocals.wav", "song.music.wav", "--overwrite"):
        assert part in res.message


def test_only_the_missing_file_is_made(tmp_path):
    song, vocals = _files(tmp_path, "song.mp3", "song.vocals.wav")
    work = Work()
    [res] = _run([song], work)
    assert work.calls == [("song.mp3", ["song.music.wav"])]
    assert res.status == "ok" and [p.name for p in res.written] == ["song.music.wav"]
    assert "kept song.vocals.wav" in res.message
    assert vocals.read_bytes() == b"old song.vocals.wav"


def test_overwrite_makes_both(tmp_path):
    song, vocals, music = _files(tmp_path, "song.mp3", "song.vocals.wav", "song.music.wav")
    work = Work()
    [res] = _run([song], work, overwrite=True)
    assert work.calls == [("song.mp3", ["song.vocals.wav", "song.music.wav"])]
    assert res.status == "ok" and res.message == ""
    assert vocals.read_bytes() == music.read_bytes() == b"new"


@pytest.mark.parametrize("overwrite", [False, True])
def test_same_output_twice_fails_the_second(tmp_path, overwrite):
    inputs = _files(tmp_path, "song.mp3", "song.flac")
    work = Work()
    first, second = _run(inputs, work, overwrite=overwrite)
    assert first.status == "ok" and second.status == "failed"
    assert "song.vocals.wav" in second.message and "song.mp3" in second.message
    assert [name for name, _ in work.calls] == ["song.mp3"]


def test_same_name_in_two_folders_collides_in_one_out_folder(tmp_path):
    inputs = []
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        inputs += _files(tmp_path / folder, "song.mp3")
    assert [r.status for r in _run(inputs, Work(), out=tmp_path / "out")] == ["ok", "failed"]
    assert [r.status for r in _run(inputs, Work())] == ["ok", "ok"]


def test_an_input_is_never_overwritten(tmp_path):
    song, vocals = _files(tmp_path, "a.mp3", "a.vocals.wav")
    first, second = _run([song, vocals], Work(), overwrite=True)
    assert first.status == "failed" and "a.vocals.wav" in first.message
    assert vocals.read_bytes() == b"old a.vocals.wav"
    assert second.status == "ok"


def test_one_failure_does_not_stop_the_batch(tmp_path):
    inputs = _files(tmp_path, "a.mp3", "b.mp3")
    ui = FakeUi()
    first, second = _run(inputs, Work(crash_on=["a.mp3"]), ui=ui)
    assert (first.status, first.message, first.written) == ("failed", "a.mp3: boom", [])
    assert second.status == "ok"
    assert ui.finished == [first, second]


def test_ctrl_c_stops_the_batch(tmp_path):
    def work(media, targets):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(_files(tmp_path, "a.mp3", "b.mp3"), work)


def test_out_folder_is_created(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    out = tmp_path / "new" / "deep"
    [res] = _run([song], Work(), out=out)
    assert res.status == "ok"
    assert sorted(p.name for p in out.iterdir()) == ["song.music.wav", "song.vocals.wav"]


def test_nothing_is_created_for_a_skipped_or_refused_file(tmp_path):
    [song] = _files(tmp_path, "song.mp3")
    blocked = tmp_path / "file"
    blocked.write_bytes(b"x")  # --out names a file, not a folder
    [res] = _run([song], Work(), out=blocked)
    assert res.status == "failed" and res.message


def test_a_failed_input_does_not_keep_its_name(tmp_path):
    inputs = _files(tmp_path, "a.mkv", "a.mp4", "a.webm")
    first, second, third = _run(inputs, Work(crash_on=["a.mkv"]))
    assert [r.status for r in (first, second, third)] == ["failed", "ok", "failed"]
    assert "already made from a.mp4" in third.message


# ------------------------------------------------------------------ run_group_batch


def NAMES(media):  # noqa: N802
    return {f"{media.stem}.speaker{n}.wav" for n in range(1, 9)} | {f"{media.stem}.background.wav"}


class GroupWork:
    """Writes one file per speaker into the folder it is given."""

    def __init__(self, speakers=2, crash_on=None, error=None, message=""):
        self.speakers, self.crash_on, self.error, self.message = speakers, crash_on, error, message
        self.calls, self.seen = [], []

    def __call__(self, media, folder):
        self.calls.append(media.name)
        assert list(folder.iterdir()) == []
        for n in range(1, self.speakers + 1):
            (folder / f"{media.stem}.speaker{n}.wav").write_bytes(f"new {n}".encode())
            self.seen.append(sorted(p.name for p in media.parent.iterdir() if p.is_file()))
            if media.name == self.crash_on:
                raise self.error or RuntimeError("boom")
        return self.message


def _group(inputs, work, out=None, overwrite=False, ui=None):
    return run_group_batch(inputs, out=out, overwrite=overwrite, names=NAMES, work=work, ui=ui or FakeUi())


def _all(folder):
    """Every entry of the folder, also temporary ones: name -> content, or None for a folder."""
    return {p.name: p.read_bytes() if p.is_file() else None for p in folder.iterdir()}


def test_group_files_appear_together(tmp_path):
    [talk] = _files(tmp_path, "talk.mp3")
    work, ui = GroupWork(message="2 speakers"), FakeUi()
    [res] = _group([talk], work, ui=ui)
    assert work.seen == [["talk.mp3"], ["talk.mp3"]]
    assert (res.status, res.message) == ("ok", "2 speakers")
    assert res.written == [tmp_path / "talk.speaker1.wav", tmp_path / "talk.speaker2.wav"]
    assert _all(tmp_path) == {"talk.mp3": b"old talk.mp3", "talk.speaker1.wav": b"new 1", "talk.speaker2.wav": b"new 2"}
    assert ui.finished == [res]


def test_group_skips_if_any_output_exists(tmp_path):
    talk, _ = _files(tmp_path, "talk.mp3", "talk.speaker2.wav")
    work = GroupWork()
    [res] = _group([talk], work)
    assert res.status == "skipped" and res.written == [] and work.calls == []
    assert "talk.speaker2.wav" in res.message and "use --overwrite" in res.message


def test_group_names_ignore_case(tmp_path):
    talk, _ = _files(tmp_path, "talk.mp3", "Talk.Speaker1.WAV")
    assert _group([talk], GroupWork())[0].status == "skipped"
    [res] = _group([talk], GroupWork(), overwrite=True)
    assert res.status == "ok"
    assert _all(tmp_path) == {"talk.mp3": b"old talk.mp3", "talk.speaker1.wav": b"new 1", "talk.speaker2.wav": b"new 2"}


def test_group_overwrite_removes_leftovers(tmp_path):
    others = ("talk.notes.txt", "talk.vocals.wav", "talk.speaker9.wav", "other.speaker3.wav")
    talk, *_ = _files(tmp_path, "talk.mp3", "talk.speaker1.wav", "talk.speaker2.wav", "talk.speaker3.wav", *others)
    (tmp_path / "talk.speaker4.wav").mkdir()  # a folder is never ours
    [res] = _group([talk], GroupWork(), overwrite=True)
    assert res.status == "ok"
    old = {name: f"old {name}".encode() for name in ("talk.mp3", *others)}
    assert _all(tmp_path) == {**old, "talk.speaker1.wav": b"new 1", "talk.speaker2.wav": b"new 2", "talk.speaker4.wav": None}


def test_group_failure_leaves_everything(tmp_path):
    inputs = _files(tmp_path, "a.mp3", "b.mp3")
    _files(tmp_path, "a.speaker1.wav", "a.speaker3.wav")
    before = _all(tmp_path)
    first, second = _group(inputs, GroupWork(crash_on="a.mp3"), overwrite=True)
    assert (first.status, first.message, first.written) == ("failed", "boom", [])
    assert second.status == "ok"
    assert _all(tmp_path) == {**before, "b.speaker1.wav": b"new 1", "b.speaker2.wav": b"new 2"}


def test_group_interrupt_leaves_everything(tmp_path):
    inputs = _files(tmp_path, "a.mp3", "b.mp3")
    _files(tmp_path, "a.speaker1.wav")
    before = _all(tmp_path)
    work = GroupWork(crash_on="a.mp3", error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _group(inputs, work, overwrite=True)
    assert _all(tmp_path) == before and work.calls == ["a.mp3"]


def _blocked(monkeypatch, *blocked, error=PermissionError):
    """Moving fails when `blocked` has the (file name, name of the folder it goes to)."""
    real = os.replace

    def replace(src, dst):
        if (Path(src).name, Path(dst).parent.name) in blocked:
            raise error(13, "Permission denied")
        real(src, dst)

    monkeypatch.setattr(batch.os, "replace", replace)


@pytest.mark.parametrize("to", ["old", "published"])
def test_group_locked_file_restores_the_old_ones(tmp_path, monkeypatch, to):
    """A program has an old file open, or a new one cannot take its place."""
    folder = tmp_path / "published"
    folder.mkdir()
    talk, *_ = _files(folder, "talk.mp3", "talk.speaker1.wav", "talk.speaker2.wav", "talk.speaker3.wav")
    if to == "published":
        (folder / "talk.speaker2.wav").unlink()  # else putting the old one back would be blocked too
    before = _all(folder)
    _blocked(monkeypatch, ("talk.speaker2.wav", to))
    [res] = _group([talk], GroupWork(), overwrite=True)
    assert res.status == "failed" and "talk.speaker2.wav" in res.message and "open in another program" in res.message
    assert _all(folder) == before


def test_group_interrupt_while_publishing_restores_the_old_ones(tmp_path, monkeypatch):
    talk, *_ = _files(tmp_path, "talk.mp3", "talk.speaker1.wav", "talk.speaker2.wav")
    before = _all(tmp_path)
    _blocked(monkeypatch, ("talk.speaker2.wav", "old"), error=lambda *a: KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _group([talk], GroupWork(), overwrite=True)
    assert _all(tmp_path) == before


def test_group_failed_restore_keeps_the_old_files(tmp_path, monkeypatch):
    folder = tmp_path / "published"
    folder.mkdir()
    talk, *_ = _files(folder, "talk.mp3", "talk.speaker1.wav", "talk.speaker2.wav")
    _blocked(monkeypatch, ("talk.speaker2.wav", "old"), ("talk.speaker1.wav", "published"))
    [res] = _group([talk], GroupWork(), overwrite=True)
    assert res.status == "failed"
    [kept] = [p for p in folder.iterdir() if p.is_dir()]
    assert (kept / "old" / "talk.speaker1.wav").read_bytes() == b"old talk.speaker1.wav"
    assert str(kept / "old") in res.message
    assert (folder / "talk.speaker2.wav").read_bytes() == b"old talk.speaker2.wav"


def test_group_interrupt_with_a_failed_restore_stops_and_says_where_the_files_are(tmp_path, monkeypatch):
    folder = tmp_path / "published"
    folder.mkdir()
    inputs = _files(folder, "a.mp3", "b.mp3", "a.speaker1.wav", "a.speaker2.wav")[:2]
    real = os.replace

    def replace(src, dst):
        if (Path(src).name, Path(dst).parent.name) == ("a.speaker2.wav", "old"):
            raise KeyboardInterrupt
        if Path(dst).parent == folder:
            raise PermissionError(13, "Permission denied")
        real(src, dst)

    monkeypatch.setattr(batch.os, "replace", replace)
    work, ui = GroupWork(), FakeUi()
    with pytest.raises(KeyboardInterrupt):
        _group(inputs, work, overwrite=True, ui=ui)
    [kept] = [p for p in folder.iterdir() if p.is_dir()]
    assert (kept / "old" / "a.speaker1.wav").read_bytes() == b"old a.speaker1.wav"
    assert str(kept / "old") in ui.warnings[0] and work.calls == ["a.mp3"]


def test_group_file_that_appears_meanwhile_is_not_replaced(tmp_path):
    [talk] = _files(tmp_path, "talk.mp3")

    def work(media, folder):
        (folder / "talk.speaker1.wav").write_bytes(b"new")
        (tmp_path / "talk.speaker1.wav").write_bytes(b"the user's")
        return ""

    [res] = _group([talk], work)
    assert res.status == "failed" and "talk.speaker1.wav" in res.message
    assert (tmp_path / "talk.speaker1.wav").read_bytes() == b"the user's"


def test_group_publishes_only_the_names_it_announced(tmp_path):
    talk, notes = _files(tmp_path, "talk.mp3", "talk.notes.txt")

    def work(media, folder):
        (folder / "talk.notes.txt").write_bytes(b"new")
        return ""

    [res] = _group([talk], work, overwrite=True)
    assert res.status == "failed" and "talk.notes.txt" in res.message
    assert notes.read_bytes() == b"old talk.notes.txt"


@pytest.mark.parametrize("second_name", ["talk.wav", "TALK.wav"])
def test_group_same_stem_twice(tmp_path, second_name):
    work = GroupWork()
    first, second = _group(_files(tmp_path, "talk.mp3", second_name), work, overwrite=True)
    assert first.status == "ok" and second.status == "failed"
    assert "already made from talk.mp3" in second.message and work.calls == ["talk.mp3"]


def test_group_same_stem_in_two_folders(tmp_path):
    inputs = []
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        inputs += _files(tmp_path / folder, "talk.mp3")
    assert [r.status for r in _group(inputs, GroupWork(), out=tmp_path / "out" / "deep")] == ["ok", "failed"]
    assert [r.status for r in _group(inputs, GroupWork())] == ["ok", "ok"]


def test_group_failed_input_does_not_keep_its_name(tmp_path):
    results = _group(_files(tmp_path, "a.mkv", "a.mp4"), GroupWork(crash_on="a.mkv"))
    assert [r.status for r in results] == ["failed", "ok"]


def test_group_never_replaces_an_input(tmp_path):
    inputs = _files(tmp_path, "talk.mp3", "talk.speaker1.wav")
    work = GroupWork()
    first, second = _group(inputs, work, overwrite=True)
    assert first.status == "failed" and "talk.speaker1.wav is also an input" in first.message
    assert work.calls == ["talk.speaker1.wav"] and second.status == "ok"
    assert inputs[1].read_bytes() == b"old talk.speaker1.wav"


def test_group_brackets_in_the_name(tmp_path):
    talk, *_ = _files(tmp_path, "Talk [1].mp3", "Talk [1].speaker1.wav", "Talk [1].speaker5.wav", "Talk 1.speaker2.wav")
    assert _group([talk], GroupWork())[0].status == "skipped"
    assert _group([talk], GroupWork(), overwrite=True)[0].status == "ok"
    assert sorted(_all(tmp_path)) == ["Talk 1.speaker2.wav", "Talk [1].mp3", "Talk [1].speaker1.wav", "Talk [1].speaker2.wav"]


def test_group_out_that_is_a_file_fails(tmp_path):
    talk, blocked = _files(tmp_path, "talk.mp3", "out")
    [res] = _group([talk], GroupWork(), out=blocked)
    assert res.status == "failed" and res.message
