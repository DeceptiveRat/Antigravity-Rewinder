"""
A message sent before the cut but delivered by a step after it was waiting at the cut, yet the rewound agent never got
it: its file was removed, or kept still marked as delivered. agy keeps each waiting message's marker, an empty file
named by the message's ID, in messages/undelivered, and leaves the message out of read.json until it is read. So such
a message gets its marker back and loses its read mark, and a message removed with its step loses its marker too.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from test_forks import CONV, base_dir, only_fork, run_cli, snapshot  # noqa: F401 (base_dir is a fixture)

START = datetime(2026, 10, 19, 5, 10, tzinfo=timezone.utc).timestamp()
MESSAGES = {15: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", 17: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            18: "cccccccc-cccc-cccc-cccc-cccccccccccc", 21: "dddddddd-dddd-dddd-dddd-dddddddddddd"}


def folder(base: Path, conv_id: str = CONV) -> Path:
    return base / "brain" / conv_id / ".system_generated" / "messages"


def write_messages(base: Path, written: dict[int, float], markers: set[int] = frozenset()) -> None:
    messages = folder(base)
    (messages / "undelivered").mkdir(parents=True, exist_ok=True)
    for step, second in written.items():
        path = messages / f"{MESSAGES[step]}.json"
        path.write_text(json.dumps({"id": MESSAGES[step], "recipient": CONV, "sender": "x", "content": "text"}), encoding="utf-8")
        os.utime(path, (START + second, START + second))
        if step in markers:
            (messages / "undelivered" / MESSAGES[step]).write_bytes(b"")
    (messages / "read.json").write_text(json.dumps({MESSAGES[step]: True for step in written if step not in markers}), encoding="utf-8")


def state(base: Path, conv_id: str = CONV) -> dict:
    """The message files, the markers with whether each is empty and has its message's time, and the read set."""
    messages = folder(base, conv_id)
    markers = {}
    for marker in (messages / "undelivered").iterdir():
        message = messages / f"{marker.name}.json"
        markers[marker.name] = (marker.stat().st_size, message.exists() and marker.stat().st_mtime == message.stat().st_mtime)
    return {
        "files": sorted(p.stem for p in messages.glob("*.json") if p.name != "read.json"),
        "markers": markers,
        "read": json.loads((messages / "read.json").read_text(encoding="utf-8")),
    }


def expected(kept: set[int], put_back: set[int]) -> dict:
    return {
        "files": sorted(MESSAGES[step] for step in kept | put_back),
        "markers": {MESSAGES[step]: (0, True) for step in put_back},
        "read": {MESSAGES[step]: True for step in sorted(kept)},
    }


CASES = [
    pytest.param(["16"], 16, {15}, id="rewind"),
    pytest.param(["19"], 19, {15, 17, 18}, id="rewind-to-a-later-prompt"),
    pytest.param(["1", "--replace-text", "NEW"], 3, set(), id="tool-change"),
    pytest.param(["15", "--subagent-exit", "keep-alive", "--replace-text", "NEW"], 16, {15}, id="report-change"),
    pytest.param(["17", "--task-status", "failed"], 18, {15, 17}, id="notification-change"),
]


@pytest.mark.parametrize("args, cut, kept", CASES)
def test_a_message_sent_before_the_cut_and_delivered_after_it_is_put_back(base_dir, monkeypatch, args, cut, kept):
    discarded = set(MESSAGES) - kept
    write_messages(base_dir, {**{step: step + 0.5 for step in kept}, **{step: cut - 0.4 for step in discarded}})

    run_cli(monkeypatch, base_dir, *args)

    assert state(base_dir) == expected(kept, discarded)


def test_a_fork_puts_the_message_back_in_its_own_copy_only(base_dir, monkeypatch):
    write_messages(base_dir, {15: 15.5, 17: 15.6, 18: 15.7, 21: 15.8})
    before = state(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--fork", "b")

    assert state(base_dir) == before
    assert state(base_dir, only_fork(base_dir)[0]) == expected({15}, {17, 18, 21})


@pytest.mark.parametrize("args, cut, kept", CASES)
def test_a_message_written_after_the_cut_goes_with_its_marker(base_dir, monkeypatch, args, cut, kept):
    discarded = set(MESSAGES) - kept
    write_messages(base_dir, {**{step: step + 0.5 for step in kept}, **{step: cut + 0.3 for step in discarded}}, markers=discarded)

    run_cli(monkeypatch, base_dir, *args)

    assert state(base_dir) == expected(kept, set())


def test_a_waiting_message_that_no_step_delivered_is_left_waiting(base_dir, monkeypatch):
    waiting = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
    write_messages(base_dir, {15: 15.5})
    path = folder(base_dir) / f"{waiting}.json"
    path.write_text(json.dumps({"id": waiting, "recipient": CONV, "content": "waiting"}), encoding="utf-8")
    os.utime(path, (START + 10, START + 10))
    (folder(base_dir) / "undelivered" / waiting).write_bytes(b"")
    os.utime(folder(base_dir) / "undelivered" / waiting, (START + 10, START + 10))

    run_cli(monkeypatch, base_dir, "16")

    assert state(base_dir) == {"files": sorted([MESSAGES[15], waiting]), "markers": {waiting: (0, True)},
                               "read": {MESSAGES[15]: True}}


def test_dry_run_says_what_it_would_put_back_and_changes_nothing(base_dir, monkeypatch, capsys):
    write_messages(base_dir, {15: 15.5, 17: 15.6, 18: 15.7, 21: 16.5})
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--dry-run")

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "put back" in line] == [
        "[DRY-RUN] Would put back 2 message(s) sent before this point but delivered after it, so a resumed session delivers them again."]
    assert snapshot(base_dir) == before


def test_the_change_says_how_many_it_put_back(base_dir, monkeypatch, capsys):
    write_messages(base_dir, {15: 15.5, 17: 15.6, 18: 15.7, 21: 16.5})

    run_cli(monkeypatch, base_dir, "16")

    assert [line for line in capsys.readouterr().out.splitlines() if "put back" in line.lower()] == [
        "  - Put back 2 message(s) sent before this point but delivered after it, so a resumed session delivers them again."]


@pytest.mark.parametrize("record", ["not json", "[]", ""])
def test_a_damaged_read_record_is_left_alone_while_the_marker_is_written(base_dir, monkeypatch, record):
    write_messages(base_dir, {15: 15.5, 17: 15.6})
    (folder(base_dir) / "read.json").write_text(record, encoding="utf-8")

    run_cli(monkeypatch, base_dir, "16")

    assert (folder(base_dir) / "read.json").read_text(encoding="utf-8") == record
    assert (folder(base_dir) / "undelivered" / MESSAGES[17]).read_bytes() == b""


def test_cleanup_removes_the_marker_of_a_notice_it_removes(base_dir, monkeypatch):
    from test_review_bugs import NOTICE_ID, add_kickstart, set_system_notice, system_message_payload

    add_kickstart(base_dir, 17)
    set_system_notice(base_dir, 18, system_message_payload(NOTICE_ID, "system", "[Notice] stopped"))
    messages = folder(base_dir)
    (messages / "undelivered").mkdir(parents=True, exist_ok=True)
    (messages / f"{NOTICE_ID}.json").write_text("{}", encoding="utf-8")
    (messages / "undelivered" / NOTICE_ID).write_bytes(b"")

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert sorted(p.name for p in messages.rglob("*")) == ["undelivered"]
