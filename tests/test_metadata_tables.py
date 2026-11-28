"""
The per-turn metadata tables shrink with the model steps. The task code skips a table the database does not have, but
the other changes deleted from both tables unconditionally, so on such a database they stopped with "no such table"
while the task change went through.
"""

import sqlite3

import pytest

from test_forks import CHILD, CONV, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)

COMMANDS = [
    pytest.param(["16"], 16, id="rewind"),
    pytest.param(["1", "--before-response"], 1, id="before-response"),
    pytest.param(["1", "--replace-text", "NEW"], 3, id="tool-intervention"),
    pytest.param(["15", "--subagent-exit", "crash"], 17, id="subagent-report"),
    pytest.param(["11", "--task-status", "failed"], 13, id="task-call"),
    pytest.param(["17", "--task-status", "failed"], 18, id="task-notification"),
]


def drop_tables(base, names: list[str]) -> None:
    for conv_id in (CONV, CHILD):
        with sqlite3.connect(base / "conversations" / f"{conv_id}.db") as conn:
            for name in names:
                conn.execute(f"DROP TABLE {name}")


def steps_left(base, conv_id: str = CONV) -> int:
    with sqlite3.connect(base / "conversations" / f"{conv_id}.db") as conn:
        return conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0]


@pytest.mark.parametrize("missing", [["gen_metadata"], ["executor_metadata"], ["gen_metadata", "executor_metadata"]])
@pytest.mark.parametrize("args, left", COMMANDS)
def test_a_database_without_metadata_tables_can_still_be_changed(base_dir, monkeypatch, args, left, missing):
    drop_tables(base_dir, missing)

    run_cli(monkeypatch, base_dir, *args)

    assert steps_left(base_dir) == left


@pytest.mark.parametrize("args, left", COMMANDS)
def test_a_table_that_exists_still_shrinks_to_the_remaining_model_steps(base_dir, monkeypatch, args, left):
    drop_tables(base_dir, ["executor_metadata"])

    run_cli(monkeypatch, base_dir, *args)

    with sqlite3.connect(base_dir / "conversations" / f"{CONV}.db") as conn:
        turns = conn.execute("SELECT COUNT(*) FROM steps WHERE step_type = 15").fetchone()[0]
        assert [row[0] for row in conn.execute("SELECT idx FROM gen_metadata ORDER BY idx")] == list(range(turns))
