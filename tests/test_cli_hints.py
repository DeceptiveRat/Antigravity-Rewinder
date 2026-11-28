"""
The commands the tool prints as examples must run as printed, against the session that was being looked at.
They used to name a script that does not exist (rewind_tool.py) and leave out which session to act on.
"""

import itertools
import shlex
import shutil
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from rewinding.Antigravity_Rewind import main
from test_forks import CONV, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)

PROGRAM = "python3 Antigravity_Rewind.py"
LAST_PROMPT = 19


def printed_commands(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if line.strip().startswith(PROGRAM)]


def run_printed(monkeypatch, command: str, *extra: str) -> None:
    words = shlex.split(command)
    assert words[:2] == PROGRAM.split()
    monkeypatch.setattr(sys, "argv", ["agy-rewind", *words[2:], *extra])
    main()


def session_options(base: Path) -> str:
    return f"-d {shlex.quote(str(base))} -c {CONV}"


def dry_run_header(step: int) -> list[str]:
    return [f"[DRY-RUN] Conversation ID: {CONV}", f"[DRY-RUN] Rewind target: delete steps >= {step}"]


def test_list_prints_a_command_that_rewinds_this_session(base_dir, monkeypatch, capsys):
    run_cli(monkeypatch, base_dir, "--list")
    [command] = printed_commands(capsys.readouterr().out)
    assert command == f"{PROGRAM} {session_options(base_dir)} {LAST_PROMPT}"

    run_printed(monkeypatch, command, "--dry-run")
    assert capsys.readouterr().out.splitlines()[:2] == dry_run_header(LAST_PROMPT)


def test_search_prints_a_command_that_rewinds_this_session(base_dir, monkeypatch, capsys):
    run_cli(monkeypatch, base_dir, "second prompt")
    [command] = printed_commands(capsys.readouterr().out)
    assert command == f"{PROGRAM} {session_options(base_dir)} {LAST_PROMPT}"

    run_printed(monkeypatch, command, "--dry-run")
    assert capsys.readouterr().out.splitlines()[:2] == dry_run_header(LAST_PROMPT)


def test_search_with_no_match_prints_no_command(base_dir, monkeypatch, capsys):
    run_cli(monkeypatch, base_dir, "text that appears nowhere")
    assert capsys.readouterr().out == "No steps found matching query: 'text that appears nowhere'\n"


@pytest.mark.parametrize("step", [0, 1, 2, 3, 5, 7, 9, 11, 15, 16, 17, 18])
def test_every_show_step_hint_names_this_session(base_dir, monkeypatch, capsys, step):
    run_cli(monkeypatch, base_dir, "--show-step", str(step))
    commands = printed_commands(capsys.readouterr().out)
    prefix = f"{PROGRAM} {session_options(base_dir)} "
    assert commands != []
    assert [command for command in commands if not command.startswith(prefix)] == []


def test_show_step_hint_for_a_prompt_runs_as_printed(base_dir, monkeypatch, capsys):
    run_cli(monkeypatch, base_dir, "--show-step", "0")
    assert printed_commands(capsys.readouterr().out) == [f"{PROGRAM} {session_options(base_dir)} 0"]

    run_printed(monkeypatch, f"{PROGRAM} {session_options(base_dir)} 0", "--dry-run")
    assert capsys.readouterr().out.splitlines()[:2] == dry_run_header(0)


AWKWARD_FOLDER_NAMES = ["with space", "it's", 'say "hi"', "$HOME", "semi;colon", "tab\there", "한글 폴더", "-starts-with-dash", "*"]


@pytest.mark.parametrize("name", AWKWARD_FOLDER_NAMES)
def test_printed_command_survives_an_awkward_folder_name(base_dir, tmp_path, monkeypatch, capsys, name):
    moved = tmp_path / name / ".gemini" / "antigravity-cli"
    shutil.copytree(base_dir, moved)

    run_cli(monkeypatch, moved, "--list")
    [command] = printed_commands(capsys.readouterr().out)
    assert shlex.split(command)[2:4] == ["-d", str(moved)]

    run_printed(monkeypatch, command, "--dry-run")
    assert capsys.readouterr().out.splitlines()[:2] == dry_run_header(LAST_PROMPT)


# Control characters and line separators are left out: a name holding a line break cannot be printed on one line
FOLDER_NAMES = st.text(st.characters(blacklist_characters="/", blacklist_categories=("Cs", "Cc", "Zl", "Zp")), min_size=1, max_size=40).filter(
    lambda name: name not in (".", "..") and len(name.encode("utf-8")) <= 200
)
COUNTER = itertools.count()


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(name=FOLDER_NAMES)
def test_printed_folder_reads_back_as_the_same_folder(base_dir, tmp_path, monkeypatch, capsys, name):
    moved = tmp_path / str(next(COUNTER)) / name / "antigravity-cli"
    shutil.copytree(base_dir, moved)
    capsys.readouterr()

    run_cli(monkeypatch, moved, "--list")
    [command] = printed_commands(capsys.readouterr().out)
    assert shlex.split(command) == [*PROGRAM.split(), "-d", str(moved), "-c", CONV, str(LAST_PROMPT)]
