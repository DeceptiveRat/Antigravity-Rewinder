"""
A report or task notification names its own message file by ID. When that file was missing, the change took the first
message file from the same sender instead, or for a notification with no known sender, any task's, and wrote the new
text into it: another report or notification was rewritten. Only the step's own file may change.
"""

import json
import os
from datetime import datetime, timezone

import pytest

from test_forks import CONV, CHILD, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)

OTHER_ID = "ffffffff-ffff-ffff-ffff-ffffffffffff"
# When step 5 of the fixture happened: an earlier message, which a change at a later step keeps
EARLIER = datetime(2026, 10, 19, 5, 10, 5, tzinfo=timezone.utc).timestamp()


def write_other_message(base, sender: str) -> tuple:
    folder = base / "brain" / CONV / ".system_generated" / "messages"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{OTHER_ID}.json"
    path.write_text(json.dumps({"id": OTHER_ID, "recipient": CONV, "sender": sender, "content": "a different message"}), encoding="utf-8")
    os.utime(path, (EARLIER, EARLIER))
    return path, path.read_bytes()


@pytest.mark.parametrize("args", [
    ["15", "--subagent-exit", "keep-alive", "--replace-old", "Worker", "--replace-new", "Helper"],
    ["15", "--subagent-exit", "crash"],
    ["15", "--subagent-exit", "complete", "--replace-text", "New report"],
])
def test_another_report_from_the_same_subagent_is_left_alone(base_dir, monkeypatch, args):
    other, before = write_other_message(base_dir, CHILD)

    run_cli(monkeypatch, base_dir, *args)

    assert other.read_bytes() == before


@pytest.mark.parametrize("sender", [f"{CONV}/task-4", f"{CONV}/task-9"])
def test_another_notification_is_left_alone(base_dir, monkeypatch, sender):
    other, before = write_other_message(base_dir, sender)

    run_cli(monkeypatch, base_dir, "17", "--task-status", "failed")

    assert other.read_bytes() == before
    own = base_dir / "brain" / CONV / ".system_generated" / "messages" / "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb.json"
    assert json.loads(own.read_text(encoding="utf-8"))["content"] == (
        f'Task id "{CONV}/task-4" finished with result:\n\nThe command exited with code 1.')
