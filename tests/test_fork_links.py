"""
A fork copies the parent's folder with links replaced by what they point to, but copied each subagent's folder with
its links kept as links. A link in a subagent's folder pointing into the original subagent by its full path then let
the fork's copy write into the original, which a fork must never change.
"""

import os

import pytest

from test_forks import CHILD, CONV, base_dir, descendants, only_fork, run_cli  # noqa: F401 (base_dir is a fixture)


@pytest.mark.parametrize("owner", [CONV, CHILD])
def test_a_link_in_the_copy_does_not_lead_back_into_the_original(base_dir, monkeypatch, owner):
    original = base_dir / "brain" / owner / "notes.md"
    original.write_text("original notes", encoding="utf-8")
    os.symlink(original, base_dir / "brain" / owner / "linked-notes.md")

    run_cli(monkeypatch, base_dir, "15", "--subagent-exit", "keep-alive", "--replace-text", "NEW", "--fork", "b")

    fork = only_fork(base_dir)[0]
    copy_owner = fork if owner == CONV else descendants(base_dir, fork)[0]
    copied_link = base_dir / "brain" / copy_owner / "linked-notes.md"
    assert (copied_link.is_symlink(), copied_link.read_text(encoding="utf-8")) == (False, "original notes")
    copied_link.write_text("written in the fork", encoding="utf-8")
    assert original.read_text(encoding="utf-8") == "original notes"
