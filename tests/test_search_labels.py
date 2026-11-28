"""
Without the optional ACTF parser, a text search reads the transcripts, and it called every step that was not a prompt
a RESPONSE, so tool results, subagent reports and system messages were shown as model responses.
"""

import pytest

from test_forks import CONV, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)


@pytest.mark.parametrize("query, lines", [
    ("first prompt", ["  Step  0 [PROMPT]: first prompt"]),
    ("ORIGINAL FILE TEXT", ["  Step  2 [TOOL RESULT]: ORIGINAL FILE TEXT"]),
    ("Worker finished", ["  Step 15 [SUBAGENT REPORT]: Worker finished the analysis"]),
    ("subagent finished", ["  Step 16 [RESPONSE]: subagent finished"]),
    ("platform notice", ["  Step 18 [SYSTEM MESSAGE]: platform notice"]),
    ("finished with result", [
        f'  Step 17 [TASK NOTIFICATION]: Task id "{CONV}/task-4" finished with result: exit code 0',
        f'  Step 21 [TASK NOTIFICATION]: Task id "{CONV}/task-2" finished with result: exit code 0',
    ]),
])
def test_each_match_is_labelled_by_what_the_step_is(base_dir, monkeypatch, capsys, query, lines):
    run_cli(monkeypatch, base_dir, query)

    shown = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  Step")]
    assert shown == lines


def test_a_step_missing_from_the_database_is_still_shown(base_dir, monkeypatch, capsys):
    """A transcript line can outlive its step, and the search must not stop on it."""
    logs = base_dir / "brain" / CONV / ".system_generated" / "logs"
    with open(logs / "transcript_full.jsonl", "a", encoding="utf-8") as f:
        f.write('{"step_index": 99, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": "orphan line"}\n')

    run_cli(monkeypatch, base_dir, "orphan line")

    shown = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  Step")]
    assert shown == ["  Step 99 [STEP]: orphan line"]


def test_a_line_without_a_step_number_is_shown_without_crashing(base_dir, monkeypatch, capsys):
    """The step number was formatted as a number, so a line without one stopped the search with a traceback."""
    logs = base_dir / "brain" / CONV / ".system_generated" / "logs"
    with open(logs / "transcript_full.jsonl", "a", encoding="utf-8") as f:
        f.write('{"type": "SYSTEM_MESSAGE", "content": "line without a number"}\n')

    run_cli(monkeypatch, base_dir, "without a number")

    assert capsys.readouterr().out == (
        "Found 1 matching step(s) for query: 'without a number':\n\n"
        "  [Timeline] (non-rewindable): line without a number\n"
    )
