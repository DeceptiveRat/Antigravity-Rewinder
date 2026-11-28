"""
A rewind removes the message files written after the cut, by their modification time, with a second of slack before
it. A report or notification that stays was removed too if its file was written within that second, so the kept
step lost its message file. A file named by a kept step's message ID now always stays.
"""

import itertools
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from test_forks import CONV, base_dir, only_fork, run_cli  # noqa: F401 (base_dir is a fixture)

START = datetime(2026, 10, 19, 5, 10, tzinfo=timezone.utc).timestamp()
# The fixture's message steps and the IDs their payloads name
MESSAGES = {15: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", 17: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            18: "cccccccc-cccc-cccc-cccc-cccccccccccc", 21: "dddddddd-dddd-dddd-dddd-dddddddddddd"}


def messages_dir(base: Path, conv_id: str = CONV) -> Path:
    return base / "brain" / conv_id / ".system_generated" / "messages"


def write_messages(base: Path, written: dict[int, float]) -> None:
    """A message file for each message step, written at the given second after the start, and a read record."""
    folder = messages_dir(base)
    folder.mkdir(parents=True, exist_ok=True)
    for step, second in written.items():
        path = folder / f"{MESSAGES[step]}.json"
        path.write_text(json.dumps({"id": MESSAGES[step], "recipient": CONV, "sender": "x", "content": "text"}), encoding="utf-8")
        os.utime(path, (START + second, START + second))
    (folder / "read.json").write_text(json.dumps({MESSAGES[step]: True for step in written}), encoding="utf-8")


def remaining(base: Path, conv_id: str = CONV) -> tuple[list[str], dict]:
    folder = messages_dir(base, conv_id)
    files = sorted(path.stem for path in folder.glob("*.json") if path.name != "read.json")
    return files, json.loads((folder / "read.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("args, kept_steps", [
    pytest.param(["16"], [15], id="rewind-just-after-a-report"),
    pytest.param(["16", "--fork", "b"], [15], id="fork-just-after-a-report"),
    pytest.param(["19"], [15, 17, 18], id="rewind-just-after-a-notice"),
    pytest.param(["17", "--task-status", "failed"], [15, 17], id="notification-just-after-a-report"),
])
def test_a_kept_steps_message_file_stays_even_if_written_just_before_the_cut(base_dir, monkeypatch, args, kept_steps):
    # Each file is written 0.5 seconds before the step after its own, so within a second of any cut just after it
    write_messages(base_dir, {step: step + 0.5 for step in MESSAGES})

    run_cli(monkeypatch, base_dir, *args)

    # A fork changes its own copy, whose messages keep their IDs
    changed = only_fork(base_dir)[0] if "--fork" in args else CONV
    assert remaining(base_dir, changed) == (sorted(MESSAGES[step] for step in kept_steps),
                                            {MESSAGES[step]: True for step in kept_steps})


def test_a_message_of_a_discarded_step_still_goes(base_dir, monkeypatch):
    write_messages(base_dir, {15: 15.2, 17: 17.2, 18: 18.2, 21: 21.2})

    run_cli(monkeypatch, base_dir, "16")

    assert remaining(base_dir) == ([MESSAGES[15]], {MESSAGES[15]: True})


COUNTER = itertools.count()


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(cut=st.sampled_from([16, 19, 20]),
       offsets=st.fixed_dictionaries({step: st.floats(-1.5, 1.5) for step in MESSAGES}))
def test_any_kept_steps_file_stays_and_late_files_go(base_dir, tmp_path, monkeypatch, cut, offsets):
    session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
    shutil.copytree(base_dir, session)
    written = {step: step + offset for step, offset in offsets.items()}
    write_messages(session, written)

    run_cli(monkeypatch, session, str(cut))

    # The oracle: a kept step's file stays. A discarded step delivered every other one, so it stays, to be delivered
    # again, if it was sent before the cut, and goes otherwise.
    expected = sorted(MESSAGES[step] for step, second in written.items() if step < cut or second < cut)
    assert remaining(session)[0] == expected
