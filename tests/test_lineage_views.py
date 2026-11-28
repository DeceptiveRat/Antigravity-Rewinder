"""
--tree orders the sessions that have no parent by when they last changed. A session with no recorded time sorted
against one with a time stopped the command with a TypeError, and one with no step count showed "None steps".
"""

import sqlite3
import sys

import pytest

from rewinding.Antigravity_Rewind import main
from test_forks import CONV, base_dir  # noqa: F401 (base_dir is a fixture)

OTHER = "33333333-3333-3333-3333-333333333333"
THIRD = "44444444-4444-4444-4444-444444444444"


def add_root(base, conv_id: str, title: str, changed: str | None, steps: int | None) -> None:
    with sqlite3.connect(base / "conversation_summaries.db") as conn:
        conn.execute("INSERT INTO conversation_summaries (conversation_id, title, last_modified_time, step_count) VALUES (?, ?, ?, ?)",
                     (conv_id, title, changed, steps or 0))
        if steps is None:
            # The column refuses NULL in the fixture's table, as it may not in a real one, so the test makes a copy without it
            conn.execute("CREATE TABLE copy AS SELECT * FROM conversation_summaries")
            conn.execute("DROP TABLE conversation_summaries")
            conn.execute("ALTER TABLE copy RENAME TO conversation_summaries")
            conn.execute("UPDATE conversation_summaries SET step_count = NULL WHERE conversation_id = ?", (conv_id,))


def tree(base, monkeypatch, capsys) -> list[str]:
    monkeypatch.setattr(sys, "argv", ["agy-rewind", "-d", str(base), "--tree"])
    main()
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith("* ")]


@pytest.mark.parametrize("changed", ["2026-11-01T00:00:00Z", "", None])
def test_sessions_without_a_time_are_listed_first(base_dir, monkeypatch, capsys, changed):
    add_root(base_dir, OTHER, "Other", changed, 3)

    roots = tree(base_dir, monkeypatch, capsys)

    parent = f'* {CONV} (Root, 22 steps): "Parent"'
    other = f'* {OTHER} (Root, 3 steps): "Other"'
    assert roots == ([parent, other] if changed else sorted([parent, other], key=lambda line: line != parent))


def test_a_session_without_a_step_count_shows_zero(base_dir, monkeypatch, capsys):
    add_root(base_dir, OTHER, "Other", "2026-11-01T00:00:00Z", None)
    add_root(base_dir, THIRD, "Third", None, 1)

    roots = tree(base_dir, monkeypatch, capsys)

    assert roots == [f'* {CONV} (Root, 22 steps): "Parent"', f'* {THIRD} (Root, 1 steps): "Third"',
                     f'* {OTHER} (Root, 0 steps): "Other"']
