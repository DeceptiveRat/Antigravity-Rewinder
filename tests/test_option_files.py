"""
Some options take text or a file: a value naming an existing file stands for the file's contents. That happened
without a word, so literal text that happened to name a file was replaced by the file's contents unseen. With
--simulate-error it also happened to text that is never a file name: --replace-text, the --simulate-error text, and
even the contents of the file given with --replace-file.
"""

import sys
from pathlib import Path

import pytest

from test_forks import CONV, add_task_logs, base_dir, run_cli, step_payload, task_logs, tool_result_payload  # noqa: F401

COMMAND_CALL = 3
WEB_CALL = 7


def note(option: str, path: Path) -> str:
    return f"[Note] {option}: read from the file {path} ({path.stat().st_size} bytes).\n"


def command_error(code: int, output: str) -> bytes:
    """How a simulated error reads in a session whose results have no command record."""
    return tool_result_payload(f"The command exited with code {code}.\nOutput:\n{output}")


@pytest.fixture
def text_file(tmp_path) -> Path:
    path = tmp_path / "chosen text.txt"
    path.write_text("TEXT FROM THE FILE\n", encoding="utf-8")
    return path


def test_task_output_from_a_file_says_so(base_dir, monkeypatch, capsys, text_file):
    add_task_logs(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--task-output", str(text_file))

    assert capsys.readouterr().err == note("--task-output", text_file)
    assert task_logs(base_dir, CONV) == {"task-2": "TEXT FROM THE FILE\n", "task-4": "TEXT FROM THE FILE\n"}


def test_per_task_output_from_a_file_names_the_task(base_dir, monkeypatch, capsys, text_file):
    add_task_logs(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--task-output", f"task-2={text_file}", "--task-output", "task-4=typed")

    assert capsys.readouterr().err == note("--task-output task-2", text_file)
    assert task_logs(base_dir, CONV) == {"task-2": "TEXT FROM THE FILE\n", "task-4": "typed"}


@pytest.mark.parametrize("value", ["typed text", "", " ", "no-such-file.txt", "\x00", "~nobody/x", "."])
def test_text_that_names_no_file_is_used_as_it_is_without_a_note(base_dir, monkeypatch, capsys, value):
    add_task_logs(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--task-output", value)

    assert capsys.readouterr().err == ""
    assert task_logs(base_dir, CONV) == {"task-2": value, "task-4": value}


def test_error_output_from_a_file_says_so(base_dir, monkeypatch, capsys, text_file):
    run_cli(monkeypatch, base_dir, str(COMMAND_CALL), "--simulate-error", "2", "--error-output", str(text_file))

    assert capsys.readouterr().err == note("--error-output", text_file)
    assert step_payload(base_dir, CONV, COMMAND_CALL + 1) == command_error(2, "TEXT FROM THE FILE")


def test_replacement_text_is_never_taken_for_a_file(base_dir, monkeypatch, capsys, text_file):
    run_cli(monkeypatch, base_dir, str(COMMAND_CALL), "--simulate-error", "1", "--replace-text", str(text_file))

    assert capsys.readouterr().err == ""
    assert step_payload(base_dir, CONV, COMMAND_CALL + 1) == command_error(1, str(text_file))


def test_simulated_error_text_is_never_taken_for_a_file(base_dir, monkeypatch, capsys, text_file):
    run_cli(monkeypatch, base_dir, str(COMMAND_CALL), f"--simulate-error={text_file}")

    assert capsys.readouterr().err == ""
    assert step_payload(base_dir, CONV, COMMAND_CALL + 1) == command_error(1, str(text_file))


def test_a_replacement_file_naming_another_file_is_used_as_written(base_dir, tmp_path, monkeypatch, capsys, text_file):
    """The file's contents were looked up as a file name again, so a file holding a path stood for that other file."""
    pointer = tmp_path / "pointer.txt"
    pointer.write_text(str(text_file), encoding="utf-8")

    run_cli(monkeypatch, base_dir, str(COMMAND_CALL), "--simulate-error", "1", "--replace-file", str(pointer))

    assert capsys.readouterr().err == ""
    assert step_payload(base_dir, CONV, COMMAND_CALL + 1) == command_error(1, str(text_file))


def test_web_content_from_a_file_says_so(base_dir, monkeypatch, capsys, text_file):
    run_cli(monkeypatch, base_dir, str(WEB_CALL), "--replace-web-content", str(text_file))

    assert capsys.readouterr().err == note("--replace-web-content", text_file)
    page = base_dir / "brain" / CONV / ".system_generated" / "steps" / str(WEB_CALL + 1) / "content.md"
    assert page.read_text(encoding="utf-8") == "TEXT FROM THE FILE\n"


def test_web_content_from_a_file_under_home_is_found_like_the_other_options(base_dir, monkeypatch, capsys):
    """--task-output and --error-output expand ~, so --replace-web-content does too."""
    home = Path.home()
    (home / "page.md").write_text("# Page under home\n", encoding="utf-8")

    run_cli(monkeypatch, base_dir, str(WEB_CALL), "--replace-web-content", "~/page.md")

    assert capsys.readouterr().err == note("--replace-web-content", home / "page.md")
    page = base_dir / "brain" / CONV / ".system_generated" / "steps" / str(WEB_CALL + 1) / "content.md"
    assert page.read_text(encoding="utf-8") == "# Page under home\n"


def test_dry_run_notes_the_file_too_and_changes_nothing(base_dir, monkeypatch, capsys, text_file):
    from test_forks import snapshot

    add_task_logs(base_dir)
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--task-output", str(text_file), "--dry-run")

    assert capsys.readouterr().err == note("--task-output", text_file)
    assert snapshot(base_dir) == before


UNREADABLE = [pytest.param(b"\xff\xfe\x00binary", id="not-text"), pytest.param(b"\x80", id="one-bad-byte")]


@pytest.mark.parametrize("content", UNREADABLE)
@pytest.mark.parametrize("option, args", [
    ("--task-output", lambda path: ["16", "--task-output", str(path)]),
    ("--task-output task-2", lambda path: ["16", "--task-output", f"task-2={path}", "--task-output", "task-4="]),
    ("--error-output", lambda path: [str(COMMAND_CALL), "--simulate-error", "1", "--error-output", str(path)]),
    ("--replace-web-content", lambda path: [str(WEB_CALL), "--replace-web-content", str(path)]),
])
def test_a_file_that_is_not_text_is_refused_before_anything_changes(base_dir, tmp_path, monkeypatch, capsys, content, option, args):
    """It was used as the text itself, so the task logs held the file's path, and nothing said so."""
    from test_forks import error_box, snapshot

    add_task_logs(base_dir)
    binary = tmp_path / "build.log"
    binary.write_bytes(content)
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, *args(binary))

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(f"{option}: the file {binary} cannot be read as text. Nothing was changed.")
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("named, used", [
    pytest.param(["task-9=typed"], {"task-2": "", "task-4": ""}, id="a-task-the-session-does-not-have"),
    pytest.param(["task-2=typed", "task-7=x", "3=y"], {"task-2": "typed", "task-4": ""}, id="among-real-ones"),
])
def test_a_value_for_a_task_this_change_does_not_affect_is_noted(base_dir, monkeypatch, capsys, named, used):
    """Such a value, often a typo, was ignored without a word."""
    add_task_logs(base_dir)
    args = ["16", "--task-output", ""]
    for value in named:
        args += ["--task-output", value]

    run_cli(monkeypatch, base_dir, *args)

    unused = sorted(f"task-{v.split('=')[0].removeprefix('task-')}" for v in named if v.split("=")[0].removeprefix("task-") not in ("2", "4"))
    assert capsys.readouterr().err == "".join(
        f"[Note] --task-output {task}: this change does not write that task's log, so the value was not used.\n" for task in unused)
    assert task_logs(base_dir, CONV) == used


def test_values_for_affected_tasks_get_no_note(base_dir, monkeypatch, capsys):
    add_task_logs(base_dir)

    run_cli(monkeypatch, base_dir, "16", "--task-output", "task-2=a", "--task-output", "task-4=b")

    assert capsys.readouterr().err == ""
    assert task_logs(base_dir, CONV) == {"task-2": "a", "task-4": "b"}
