"""
--cleanup must look for the same kickstart tokens the proxy strips. The proxy takes its token from AGY_KICKSTART_TOKEN
(or uses __AGY_KICKSTART__) and also from ~/.kickstart_token, while --cleanup used to know only __AGY_KICKSTART__,
so a kickstart sent with a custom token stayed in the session after cleaning up.
"""

import itertools
import json
import os
import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from rewinding.interceptor import KickstartStripper
from test_forks import CONV, base_dir, error_box, run_cli, snapshot  # noqa: F401 (base_dir is a fixture)
from test_review_bugs import ProxyFlow, set_prompt, step_types, text_turn, wrapped_request

DEFAULT = "__AGY_KICKSTART__"
PROMPT_STEP = 19


def configure(monkeypatch, tmp_path: Path, env: str | None, file: str | bytes | None) -> None:
    """Sets the two places a token can come from, in a home folder of the test's own."""
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    if env is None:
        monkeypatch.delenv("AGY_KICKSTART_TOKEN", raising=False)
    else:
        monkeypatch.setenv("AGY_KICKSTART_TOKEN", env)
    token_file = home / ".kickstart_token"
    if isinstance(file, bytes):
        token_file.write_bytes(file)
    elif isinstance(file, str):
        token_file.write_text(file, encoding="utf-8")
    elif token_file.exists():
        token_file.unlink()


def proxy_strips(typed: str) -> bool:
    flow = ProxyFlow([text_turn("user", "Real task"), text_turn("user", wrapped_request(typed)), text_turn("model", "Answer")])
    KickstartStripper().request(flow)
    return len(json.loads(flow.request.get_text())["contents"]) == 2


def cleanup_removes(base: Path, monkeypatch, typed: str, *options: str) -> bool:
    set_prompt(base, PROMPT_STEP, typed)
    before = step_types(base)
    run_cli(monkeypatch, base, "--cleanup", *options)
    after = step_types(base)
    assert after in (before, before[:PROMPT_STEP] + before[PROMPT_STEP + 1:])
    return after != before


def oracle_tokens(env: str | None, file: str | bytes | None) -> set[str]:
    """What the proxy strips, written out plainly: the environment's token or the default, and the file's token."""
    tokens = set()
    environment_token = DEFAULT if env is None else env
    if environment_token:
        tokens.add(environment_token)
    if isinstance(file, str) and file.strip():
        tokens.add(file.strip())
    return tokens


ENVIRONMENTS = [None, "CUSTOM_TOKEN", ""]
FILES = [None, "FILE_TOKEN", "  FILE_TOKEN \n", "", "   \n", b"\xff\xfe not text", "CUSTOM_TOKEN"]
PROMPTS = [DEFAULT, "CUSTOM_TOKEN", "FILE_TOKEN"]


@pytest.mark.parametrize("env", ENVIRONMENTS)
@pytest.mark.parametrize("file", FILES)
@pytest.mark.parametrize("typed", PROMPTS)
def test_cleanup_finds_exactly_the_tokens_the_proxy_strips(base_dir, tmp_path, monkeypatch, env, file, typed):
    configure(monkeypatch, tmp_path, env, file)
    expected = typed in oracle_tokens(env, file)

    assert (proxy_strips(typed), cleanup_removes(base_dir, monkeypatch, typed)) == (expected, expected)


@pytest.mark.parametrize("typed, removed", [("CHOSEN", True), ("CUSTOM_TOKEN", False), ("FILE_TOKEN", False), (DEFAULT, False)])
def test_a_named_token_replaces_the_configured_ones(base_dir, tmp_path, monkeypatch, typed, removed):
    configure(monkeypatch, tmp_path, "CUSTOM_TOKEN", "FILE_TOKEN")

    assert cleanup_removes(base_dir, monkeypatch, typed, "--kickstart-token", "CHOSEN") == removed


@pytest.mark.parametrize("token", ["", " ", "\n\t"])
def test_a_blank_named_token_is_refused_before_anything_changes(base_dir, monkeypatch, capsys, token):
    """A blank token matched every empty prompt, so those prompts would have been deleted as kickstarts."""
    set_prompt(base_dir, PROMPT_STEP, "")
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "--cleanup", "--kickstart-token", token)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box("--kickstart-token cannot be blank.")
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("env, file, named", [
    pytest.param(None, None, f"'{DEFAULT}'", id="default"),
    pytest.param("CUSTOM_TOKEN", None, "'CUSTOM_TOKEN'", id="environment"),
    pytest.param(None, "FILE_TOKEN", f"'FILE_TOKEN' or '{DEFAULT}'", id="file-and-default"),
    pytest.param("CUSTOM_TOKEN", "FILE_TOKEN", "'FILE_TOKEN' or 'CUSTOM_TOKEN'", id="file-and-environment"),
    pytest.param("CUSTOM_TOKEN", "CUSTOM_TOKEN", "'CUSTOM_TOKEN'", id="same-token-twice"),
])
def test_nothing_found_names_every_token_looked_for(base_dir, tmp_path, monkeypatch, capsys, env, file, named):
    configure(monkeypatch, tmp_path, env, file)
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert capsys.readouterr().out == f"No kickstart step containing token {named} was found in conversation {CONV}.\n"
    assert snapshot(base_dir) == before


def test_dry_run_names_the_token_each_kickstart_matched(base_dir, tmp_path, monkeypatch, capsys):
    configure(monkeypatch, tmp_path, None, "FILE_TOKEN")
    set_prompt(base_dir, 0, DEFAULT)
    set_prompt(base_dir, PROMPT_STEP, "FILE_TOKEN")
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup", "--dry-run")

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("[DRY-RUN] Found")] == [
        f"[DRY-RUN] Found kickstart prompt at Step {PROMPT_STEP} containing token 'FILE_TOKEN'.",
        f"[DRY-RUN] Found kickstart prompt at Step 0 containing token '{DEFAULT}'.",
    ]
    assert snapshot(base_dir) == before


def test_tests_never_see_the_developers_token_settings():
    """The suite must give the same result on any machine, whatever token its owner has set up."""
    assert "AGY_KICKSTART_TOKEN" not in os.environ
    assert list(Path(os.path.expanduser("~")).iterdir()) == []


TOKENS = st.text(st.characters(blacklist_categories=("Cs", "Cc")), min_size=1, max_size=30).map(str.strip).filter(bool)
COUNTER = itertools.count()


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(token=TOKENS)
def test_a_token_works_the_same_wherever_it_is_set(base_dir, tmp_path, monkeypatch, token):
    results = []
    # The "=" form, because argparse takes a separate value such as "-x" for an option
    for env, file, options in [(token, None, ()), (None, token, ()), (None, None, (f"--kickstart-token={token}",))]:
        session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
        shutil.copytree(base_dir, session)
        configure(monkeypatch, tmp_path / str(next(COUNTER)), env, file)
        results.append((proxy_strips(token) if not options else True, cleanup_removes(session, monkeypatch, token, *options)))

    assert results == [(True, True)] * 3
