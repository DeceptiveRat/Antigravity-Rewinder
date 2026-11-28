"""
Files are found with glob, which reads [, ], * and ? in the folder's own path as a pattern. In a folder such as
"sessions [old]", the tool found no conversation at all, and the stores it lists with glob (chunks, messages, task
logs, subagent records) were silently left out of a change. A command must do exactly the same in any folder.
"""

import json
import shutil
from pathlib import Path

import pytest

from test_forks import add_task_logs, base_dir, run_cli, snapshot  # noqa: F401 (base_dir is a fixture)
from test_review_bugs import add_kickstart, write_message_file

NAMES = ["[0]", "sessions [old]", "a*b", "what?", "[!x]", "[]", "*"]
# Each command is told what the task logs should hold, and none writes a message under a new random ID, so two runs
# can be compared file by file
COMMANDS = [
    pytest.param(["16", "--task-output", ""], id="rewind"),
    pytest.param(["1", "--replace-text", "NEW", "--task-output", ""], id="tool-intervention"),
    pytest.param(["15", "--subagent-exit", "keep-alive", "--replace-old", "Worker", "--replace-new", "Helper",
                  "--task-output", ""], id="subagent-report"),
    pytest.param(["17", "--task-status", "failed", "--task-output", ""], id="task-notification"),
    pytest.param(["--cleanup"], id="cleanup"),
]


def prepare(base: Path) -> None:
    """Gives the session the stores glob lists: chunks (in the fixture), messages, task logs and a subagent record,
    and a kickstart for --cleanup to remove."""
    add_task_logs(base)
    add_kickstart(base, 19)
    write_message_file(base, "eeeeeeee-0000-0000-0000-000000000000", "system")
    subagents = base / "brain" / "11111111-1111-1111-1111-111111111111" / ".system_generated" / "subagents"
    subagents.mkdir(parents=True, exist_ok=True)
    (subagents / "late.json").write_text(json.dumps({"spawnStepIndex": 20}), encoding="utf-8")


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", NAMES)
def test_a_command_does_the_same_in_any_folder(base_dir, tmp_path, monkeypatch, capsys, name, command):
    prepare(base_dir)
    plain = tmp_path / "plain" / "antigravity-cli"
    awkward = tmp_path / name / "antigravity-cli"
    shutil.copytree(base_dir, plain)
    shutil.copytree(base_dir, awkward)

    run_cli(monkeypatch, plain, *command)
    run_cli(monkeypatch, awkward, *command)
    capsys.readouterr()

    assert sorted(snapshot(awkward)) == sorted(snapshot(plain))
    for name_in_tree, data in snapshot(plain).items():
        if not name_in_tree.endswith(".db"):
            assert snapshot(awkward)[name_in_tree] == data, name_in_tree
