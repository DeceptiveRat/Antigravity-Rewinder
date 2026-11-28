"""
--cleanup removes kickstart steps and moves every later step, and its folder, down by one. A step can name another
step's folder, as a view of a page that read_url_content saved does, and that reference must follow the folder.
Only references to the step's own folder used to be updated, so the others named a folder now holding something else.
"""

import itertools
import json
import re
import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from test_forks import CHILD, CONV, base_dir, bytes_field, int_field, open_db, run_cli  # noqa: F401 (base_dir)
from test_review_bugs import FOLDERS, add_kickstart, numbered_metadata, transcript_files

HOME = "/home/someone/.gemini/antigravity-cli"


def folder_path(number: int, conv_id: str = CONV) -> str:
    return f"{HOME}/brain/{conv_id}/{FOLDERS}/{number}/content.md"


def referring_text(targets: list[int], conv_id: str = CONV) -> str:
    return "Viewed " + ", ".join(folder_path(target, conv_id) for target in targets)


def referring_step(idx: int, targets: list[int], conv_id: str = CONV) -> bytes:
    """A result whose text names other steps' folders, with its own index in its metadata."""
    observation = bytes_field(1, referring_text(targets, conv_id).encode())
    return int_field(1, 132) + bytes_field(5, numbered_metadata(idx)) + bytes_field(140, bytes_field(2, observation))


def renumbered(number: int, removed: list[int]) -> int:
    """The oracle: a step, and its folder, moves down once for every removed step before it."""
    return number - sum(1 for step in removed if step < number)


def setup_session(base: Path, kickstarts: list[int], references: dict[int, list[int]], conv_id: str = CONV) -> None:
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        for step, targets in references.items():
            conn.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (referring_step(step, targets, conv_id), step))
    for path in transcript_files(base):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] in references:
                record["content"] = referring_text(references[record["step_index"]], conv_id)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    for number in range(22):
        folder = base / "brain" / CONV / ".system_generated" / "steps" / str(number)
        folder.mkdir(parents=True)
        (folder / "content.md").write_text(f"page saved by step {number}", encoding="utf-8")
    for step in kickstarts:
        add_kickstart(base, step)
        shutil.rmtree(base / "brain" / CONV / ".system_generated" / "steps" / str(step))


def stored_steps(base: Path) -> dict[int, bytes]:
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        return dict(conn.execute("SELECT idx, step_payload FROM steps ORDER BY idx"))


def page_in(base: Path, number: int) -> str:
    return (base / "brain" / CONV / ".system_generated" / "steps" / str(number) / "content.md").read_text(encoding="utf-8")


CASES = [
    pytest.param([6], {10: [8], 12: [12], 14: [3]}, id="earlier-later-own"),
    pytest.param([6], {8: [7, 9, 20]}, id="several-in-one-step"),
    pytest.param([6, 19], {10: [8], 20: [12, 21]}, id="two-kickstarts"),
    pytest.param([19], {20: [18], 21: [20]}, id="only-later-ones-move"),
    pytest.param([3, 4], {10: [5, 9]}, id="consecutive-kickstarts"),
]


@pytest.mark.parametrize("kickstarts, references", CASES)
def test_every_reference_follows_its_folder(base_dir, monkeypatch, kickstarts, references):
    setup_session(base_dir, kickstarts, references)

    run_cli(monkeypatch, base_dir, "--cleanup")

    steps = stored_steps(base_dir)
    for step, targets in references.items():
        moved = [renumbered(target, kickstarts) for target in targets]
        assert steps[renumbered(step, kickstarts)] == referring_step(renumbered(step, kickstarts), moved)
        for target, new_target in zip(targets, moved):
            assert page_in(base_dir, new_target) == f"page saved by step {target}"


@pytest.mark.parametrize("kickstarts, references", CASES)
def test_transcripts_name_the_same_folders_as_the_database(base_dir, monkeypatch, kickstarts, references):
    setup_session(base_dir, kickstarts, references)

    run_cli(monkeypatch, base_dir, "--cleanup")

    expected = {renumbered(step, kickstarts): referring_text([renumbered(t, kickstarts) for t in targets])
                for step, targets in references.items()}
    for path in transcript_files(base_dir):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert {r["step_index"]: r["content"] for r in records if r["step_index"] in expected} == expected


def test_folders_of_another_conversation_are_left_alone(base_dir, monkeypatch):
    """A subagent's folders have their own numbers, which the parent's cleanup does not move."""
    setup_session(base_dir, [6], {10: [8, 12]}, conv_id=CHILD)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert stored_steps(base_dir)[9] == referring_step(9, [8, 12], conv_id=CHILD)


@pytest.mark.parametrize("text", [
    f"{HOME}/brain/{CONV}/{FOLDERS}/8",
    f"{HOME}/brain/{CONV}/{FOLDERS}/8x/content.md",
    f"{HOME}/brain/{CONV}/{FOLDERS}//8/content.md",
    f"{HOME}/brain/{CONV}/{FOLDERS}/-8/content.md",
    "",
    "\x00",
])
def test_text_that_is_not_a_folder_reference_stays(base_dir, monkeypatch, text):
    with open_db(base_dir / "conversations" / f"{CONV}.db") as conn:
        payload = int_field(1, 132) + bytes_field(140, bytes_field(2, bytes_field(1, text.encode())))
        conn.execute("UPDATE steps SET step_payload = ? WHERE idx = 10", (payload,))
    add_kickstart(base_dir, 6)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert stored_steps(base_dir)[9] == payload


COUNTER = itertools.count()


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(kickstart=st.sampled_from([3, 6, 9, 12, 19]),
       references=st.dictionaries(st.sampled_from([1, 2, 5, 8, 10, 14, 20, 21]), st.lists(st.integers(0, 21), min_size=1, max_size=4), max_size=3))
def test_any_references_follow_their_folders(base_dir, tmp_path, monkeypatch, kickstart, references):
    references = {step: targets for step, targets in references.items() if step != kickstart and kickstart not in targets}
    session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
    shutil.copytree(base_dir, session)
    setup_session(session, [kickstart], references)

    run_cli(monkeypatch, session, "--cleanup")

    steps = stored_steps(session)
    for step, targets in references.items():
        new_step = renumbered(step, [kickstart])
        assert steps[new_step] == referring_step(new_step, [renumbered(t, [kickstart]) for t in targets])
    folder_numbers = sorted(int(p.name) for p in (session / "brain" / CONV / ".system_generated" / "steps").iterdir())
    assert folder_numbers == list(range(21))
    assert [page_in(session, renumbered(n, [kickstart])) for n in range(22) if n != kickstart] == [
        f"page saved by step {n}" for n in range(22) if n != kickstart]
