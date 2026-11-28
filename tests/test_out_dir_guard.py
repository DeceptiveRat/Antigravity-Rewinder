"""
--out-dir copies the session folder and changes the copy. A destination inside the source made the copy include
itself, level after level, until Python's recursion limit, with a full copy at each level. A destination that holds
the source wrote the copy into the folder above the original, and the change then reached the original itself.
Either is refused before anything is copied.
"""

import os
import sqlite3

import pytest

from test_forks import CONV, base_dir, error_box, run_cli, snapshot  # noqa: F401 (base_dir is a fixture)


def refusal(source) -> str:
    return error_box(f"--out-dir must be a folder outside {source}, and must not hold it. Nothing was copied.")


def place(base_dir, where: str):
    """Destinations that overlap the source folder, which is base_dir: .../.gemini/antigravity-cli."""
    return {
        "inside": base_dir / "experiments" / "run1",
        "inside-an-existing-folder": base_dir / "brain" / "copy",
        "the-source-itself": base_dir,
        "above-the-source": base_dir.parent,
        "far-above-the-source": base_dir.parent.parent,
    }[where]


PLACES = ["inside", "inside-an-existing-folder", "the-source-itself", "above-the-source", "far-above-the-source"]


@pytest.mark.parametrize("command", [["16"], ["1", "--replace-text", "NEW"], ["--cleanup"], ["16", "--dry-run"]])
@pytest.mark.parametrize("where", PLACES)
def test_an_overlapping_destination_is_refused_before_anything_is_copied(base_dir, monkeypatch, capsys, where, command):
    root = base_dir.parent.parent
    before = snapshot(root)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, *command, "-o", str(place(base_dir, where)))

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == refusal(base_dir)
    assert snapshot(root) == before


def test_a_link_that_leads_inside_the_source_is_refused(base_dir, tmp_path, monkeypatch, capsys):
    link = tmp_path / "looks-elsewhere"
    os.symlink(base_dir / "brain", link)
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "16", "-o", str(link / "copy"))

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == refusal(base_dir)
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("name", ["copy", "antigravity-cli-copy", "antigravity-cli2"])
def test_a_separate_destination_still_gets_the_change_and_the_original_stays(base_dir, tmp_path, monkeypatch, name):
    """A sibling whose name starts like the source's is still outside it."""
    destination = base_dir.parent / name
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "16", "-o", str(destination))

    assert snapshot(base_dir) == before
    with sqlite3.connect(destination / "conversations" / f"{CONV}.db") as conn:
        assert [row[0] for row in conn.execute("SELECT idx FROM steps ORDER BY idx")] == list(range(16))
