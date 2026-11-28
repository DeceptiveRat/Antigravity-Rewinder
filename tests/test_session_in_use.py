"""
agy holds presence/<conversation>.lock with flock while it has a session open. Every change deleted that file and
edited the session anyway, so a running agy could overwrite the change, or carry on from a state it never wrote.
A change now refuses while the lock is held; reading, a dry run and a fork, which leaves the original alone, still work.
"""

import fcntl
import os
from contextlib import contextmanager

import pytest

from rewinding.tui import RewindTUIApp
from test_forks import CHILD, CONV, base_dir, error_box, run_cli, snapshot  # noqa: F401 (base_dir is a fixture)


@contextmanager
def held_by_agy(base, conv_id: str = CONV):
    """Holds the session's lock the way a running agy does: an exclusive flock on its presence file."""
    lock = base / "presence" / f"{conv_id}.lock"
    lock.parent.mkdir(exist_ok=True)
    with open(lock, "a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield lock
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def refusal(conv_id: str = CONV) -> str:
    return error_box(f"agy has conversation {conv_id} open: its presence lock is held. Close it in agy first, or the "
                     "change could be overwritten. Nothing was changed.")


CHANGES = [["16"], ["1", "--before-response"], ["1", "--replace-text", "NEW"], ["15", "--subagent-exit", "crash"],
           ["17", "--task-status", "failed"], ["--cleanup"], ["16", "-o", "COPY"]]


@pytest.mark.parametrize("command", CHANGES, ids=[" ".join(c) for c in CHANGES])
def test_a_change_is_refused_while_agy_has_the_session_open(base_dir, tmp_path, monkeypatch, capsys, command):
    command = [str(tmp_path / "copy") if part == "COPY" else part for part in command]
    with held_by_agy(base_dir) as lock:
        before = snapshot(base_dir)
        with pytest.raises(SystemExit) as exit_info:
            run_cli(monkeypatch, base_dir, *command)
        after = snapshot(base_dir)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == refusal()
    assert after == before
    assert lock.exists()
    assert not (tmp_path / "copy").exists()


def test_a_report_change_is_refused_while_agy_has_the_subagent_open(base_dir, monkeypatch, capsys):
    with held_by_agy(base_dir, CHILD):
        before = snapshot(base_dir)
        with pytest.raises(SystemExit) as exit_info:
            run_cli(monkeypatch, base_dir, "15", "--subagent-exit", "crash")
        after = snapshot(base_dir)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == refusal(CHILD)
    assert after == before


READS = [["--list"], ["--show-step", "3"], ["second prompt"], ["16", "--dry-run"], ["--cleanup", "--dry-run"], ["16", "--fork", "b"]]


@pytest.mark.parametrize("command", READS, ids=[" ".join(c) for c in READS])
def test_reading_a_dry_run_and_a_fork_still_work_while_the_session_is_open(base_dir, monkeypatch, capsys, command):
    with held_by_agy(base_dir):
        originals = {name: data for name, data in snapshot(base_dir).items() if CONV in name and "presence" not in name}
        run_cli(monkeypatch, base_dir, *command)
        assert {name: data for name, data in snapshot(base_dir).items() if name in originals} == originals
    assert "Error" not in capsys.readouterr().err


def test_a_stale_lock_file_does_not_stop_a_change_and_is_removed(base_dir, monkeypatch):
    lock = base_dir / "presence" / f"{CONV}.lock"
    lock.parent.mkdir()
    lock.write_bytes(b"")

    run_cli(monkeypatch, base_dir, "16")

    assert not lock.exists()


def test_the_tui_refuses_too_and_says_why(base_dir):
    app = RewindTUIApp(str(base_dir), CONV)
    app.cursor = 16
    with held_by_agy(base_dir):
        before = snapshot(base_dir)
        ok, message = app.execute_action_rewind()
        after = snapshot(base_dir)

    assert (ok, message) == (False, f"Rewind failed: agy has conversation {CONV} open: its presence lock is held. "
                                    "Close it in agy first, or the change could be overwritten. Nothing was changed.")
    assert after == before


def test_a_lock_file_that_cannot_be_opened_counts_as_held(base_dir, monkeypatch, capsys):
    """If the tool cannot check, it must not assume the session is free."""
    lock = base_dir / "presence" / f"{CONV}.lock"
    lock.parent.mkdir()
    lock.write_bytes(b"")
    os.chmod(lock, 0)
    try:
        if os.access(lock, os.R_OK):
            pytest.skip("running as a user who can read any file")
        with pytest.raises(SystemExit):
            run_cli(monkeypatch, base_dir, "16")
    finally:
        os.chmod(lock, 0o600)
    assert capsys.readouterr().err == refusal()
