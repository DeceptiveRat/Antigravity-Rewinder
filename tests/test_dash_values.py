"""
argparse takes a value that starts with "-" and holds no space, such as "--verbose", for an option, so
--replace-old --verbose stopped with "expected one argument", and nothing said that --replace-old=--verbose works.
"""

import pytest

from test_forks import CONV, base_dir, run_cli, snapshot, step_payload, tool_result_payload  # noqa: F401 (base_dir)
from test_review_bugs import set_step_payload

OPTIONS = [
    ("--replace-old", "--replace-old"), ("--replace-new", "--replace-new"), ("--replace-text", "--replace-text"),
    ("--replace-file", "--replace-file"), ("--error-output", "--error-output"),
    ("--replace-web-content", "--replace-web-content"), ("--choice", "--choice"), ("--write-in", "--write-in"),
    ("--subagent-error-msg", "--subagent-error-msg"), ("--task-status", "--task-status"),
    ("--task-output", "--task-output/--task-log"), ("--task-log", "--task-output/--task-log"),
    ("--kickstart-token", "--kickstart-token"),
]


def hint(shown: str) -> str:
    first = shown.split("/")[0]
    return f'argument {shown}: expected one argument. If the value starts with "-", write it as {first}=VALUE.'


def error_line(err: str) -> str:
    """The error, without the program's name, which depends on how Python was started."""
    return err.splitlines()[-1].split(": error: ", 1)[1]


@pytest.mark.parametrize("value", ["--verbose", "-:", "-x", "--"])
@pytest.mark.parametrize("typed, shown", OPTIONS)
def test_a_value_taken_for_an_option_explains_the_equals_form(base_dir, monkeypatch, capsys, typed, shown, value):
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "1", typed, value)

    assert exit_info.value.code == 2
    assert error_line(capsys.readouterr().err) == hint(shown)
    assert snapshot(base_dir) == before


def test_other_argument_errors_keep_their_own_message(base_dir, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "15", "--subagent-exit", "bogus")

    assert exit_info.value.code == 2
    assert error_line(capsys.readouterr().err) == (
        "argument --subagent-exit: invalid choice: 'bogus' (choose from crash, complete, keep-alive)")


@pytest.mark.parametrize("old, new, typed", [
    ("--verbose", "--quiet", ("--replace-old=--verbose", "--replace-new=--quiet")),
    ("-x", "-y", ("--replace-old=-x", "--replace-new=-y")),
    ("level 3", "-1", ("--replace-old", "level 3", "--replace-new", "-1")),
])
def test_values_that_start_with_a_dash_work_in_the_forms_argparse_accepts(base_dir, monkeypatch, old, new, typed):
    set_step_payload(base_dir, CONV, 2, tool_result_payload(f"run with {old} now"))

    run_cli(monkeypatch, base_dir, "1", *typed)

    assert step_payload(base_dir, CONV, 2) == tool_result_payload(f"run with {new} now")
