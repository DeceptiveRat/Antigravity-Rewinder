"""
The TUI classifies every step when it loads a session, and each classification read the transcript again from the
start, so loading took time in proportion to the square of the session's length (about 3 seconds for 1,000 steps,
and again after every action). The transcript is now read once per load, and every step must be classified exactly
as it is on its own.
"""

import builtins
import json
import sqlite3
from pathlib import Path

import pytest

from rewinding.Antigravity_Rewind import detect_step_info
from rewinding.tui import SessionDataLoader
from test_forks import CONV, base_dir  # noqa: F401 (a fixture)


def logs(base: Path) -> Path:
    return base / "brain" / CONV / ".system_generated" / "logs"


def categories_one_by_one(base: Path, steps: list[int]) -> list[tuple]:
    return [detect_step_info(str(base), CONV, step) for step in steps]


def loaded_categories(base: Path) -> list[tuple]:
    return [(item.category, item.detail) for item in SessionDataLoader(str(base), CONV).steps]


def all_steps(base: Path) -> list[int]:
    with sqlite3.connect(base / "conversations" / f"{CONV}.db") as conn:
        return [row[0] for row in conn.execute("SELECT idx FROM steps ORDER BY idx")]


def rewrite_full_transcript(base: Path, change) -> None:
    path = logs(base) / "transcript_full.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(line + "\n" for line in change(records)), encoding="utf-8")


LAYOUTS = {
    "as-written": lambda records: [json.dumps(r) for r in records],
    "full-lacks-steps-the-compact-one-has": lambda records: [json.dumps(r) for r in records if r["step_index"] not in (1, 15, 17)],
    "duplicate-lines": lambda records: [json.dumps(r) for r in records] + [json.dumps({**records[15], "content": "no sender"})],
    "malformed-lines": lambda records: ["not json", "[1, 2]", '{"step_index": 3, "tool_calls": "x"}', '{"step_index": 9, "tool_calls": [1]}']
                                       + [json.dumps(r) for r in records],
    "no-full-transcript": lambda records: [],
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_loading_classifies_every_step_as_it_is_on_its_own(base_dir, layout):
    rewrite_full_transcript(base_dir, LAYOUTS[layout])
    if layout == "no-full-transcript":
        (logs(base_dir) / "transcript_full.jsonl").unlink()

    assert loaded_categories(base_dir) == categories_one_by_one(base_dir, all_steps(base_dir))


def make_long_session(base: Path, count: int) -> None:
    """Replaces the fixture's steps with count tool calls and results, which are the steps the transcript decides."""
    with sqlite3.connect(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("DELETE FROM steps")
        conn.executemany("INSERT INTO steps VALUES (?, ?, 3, ?)", [(i, 15 if i % 2 else 132, b"x") for i in range(count)])
    records = [{"step_index": i, "type": "PLANNER_RESPONSE", "source": "MODEL", "tool_calls": [{"name": "view_file", "args": {}}]}
               for i in range(count)]
    for name in ("transcript_full.jsonl", "transcript.jsonl"):
        (logs(base) / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.mark.parametrize("count", [10, 200])
def test_a_load_reads_the_transcript_a_fixed_number_of_times(base_dir, monkeypatch, count):
    make_long_session(base_dir, count)
    transcript = str(logs(base_dir) / "transcript_full.jsonl")
    opened = []
    real_open = builtins.open

    def counting_open(file, *args, **kwargs):
        if str(file) == transcript:
            opened.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    SessionDataLoader(str(base_dir), CONV)

    assert len(opened) == 2
