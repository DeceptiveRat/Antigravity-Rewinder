"""
Each command opens the session's databases and closed them only on the paths it expected. When something it called
failed instead, such as reading a damaged transcript or a replacement file that is not text, the database stayed
open for as long as the error was kept, and Python later reported it as "unclosed database". Every database must be
closed however a command ends.
"""

import gc
import sqlite3
import warnings

import pytest

from rewinding.tui import SessionDataLoader
from test_forks import CHILD, CONV, base_dir, open_database_handles, run_cli  # noqa: F401 (base_dir is a fixture)

NOT_TEXT = b"\xff\xfe\x00 not text"


def damage_references(base) -> None:
    """A parent_references table without the column the commands look rows up by, which they meet after opening."""
    with sqlite3.connect(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("DROP TABLE parent_references")
        conn.execute("CREATE TABLE parent_references (position INTEGER, data BLOB)")
    conn.close()


def damage_references_with_a_kickstart(base) -> None:
    from test_review_bugs import add_kickstart

    add_kickstart(base, 19)
    damage_references(base)


def replacement_file(base):
    path = base.parent / "replacement.bin"
    path.write_bytes(NOT_TEXT)
    return path


def damage_child_database(base) -> None:
    (base / "conversations" / f"{CHILD}.db").write_bytes(b"not a database at all")


FAILURES = [
    pytest.param(damage_references, lambda base: ["19"], id="rewind-with-a-damaged-table"),
    pytest.param(lambda base: None, lambda base: ["1", "--replace-file", str(replacement_file(base))], id="tool-change-with-a-file-that-is-not-text"),
    pytest.param(lambda base: None, lambda base: ["17", "--replace-file", str(replacement_file(base))], id="task-change-with-a-file-that-is-not-text"),
    pytest.param(damage_child_database, lambda base: ["15", "--subagent-exit", "crash"], id="report-change-with-a-damaged-subagent"),
    pytest.param(damage_references_with_a_kickstart, lambda base: ["--cleanup"], id="cleanup-with-a-damaged-table"),
]


@pytest.mark.parametrize("damage, args", FAILURES)
def test_a_failed_command_leaves_no_database_open(base_dir, monkeypatch, capsys, damage, args):
    damage(base_dir)
    command = args(base_dir)
    gc.collect()
    gc.disable()
    try:
        before = open_database_handles()
        with pytest.raises(SystemExit) as exit_info:
            run_cli(monkeypatch, base_dir, *command)
        # The error is still held here, as it is until a caller lets go of it
        assert (exit_info.value.code, open_database_handles()) == (1, before)
    finally:
        gc.enable()
    assert capsys.readouterr().err.startswith("\n" + "!" * 80 + "\nError: ")


@pytest.mark.parametrize("damaged", ["conversation_summaries.db", f"conversations/{CONV}.db"])
def test_loading_a_damaged_session_in_the_tui_leaves_no_database_open(base_dir, damaged):
    (base_dir / damaged).write_bytes(b"not a database at all")
    gc.collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        SessionDataLoader(str(base_dir), CONV)
        gc.collect()

    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []
