"""
Changing what a subagent reported changes the subagent's own record of sending it, and nothing else in its history.

The report names the subagent's step that sent it. The edit used to replace the search text in every kept step of the
subagent's database, its own tool results included, while the transcripts changed one step earlier than the step that
sent the report. Now only the sending step changes, only where it holds the whole report, and in every store alike.
"""

import itertools
import json
import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from test_forks import CHILD, CONV, base_dir, bytes_field, run_cli, system_message_payload  # noqa: F401 (base_dir)
from test_review_bugs import MESSAGE_ID, child_steps, set_step_payload, shape_plain, transcript_files

REPORT_STEP = 15
SENDING_STEP = 2


def set_report(base: Path, report: str) -> None:
    set_step_payload(base, CONV, REPORT_STEP, system_message_payload(MESSAGE_ID, CHILD, report, child_step=SENDING_STEP))


def as_json(arguments: dict, style: str) -> str:
    """JSON as different writers spell it: keeping characters (Go, JavaScript), escaped to ASCII, or Go's HTML escapes."""
    if style == "ascii":
        return json.dumps(arguments)
    text = json.dumps(arguments, ensure_ascii=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026") if style == "go" else text


def sending_payload(report: str, extra: bytes = b"", style: str = "kept", note: str | None = None) -> bytes:
    """How the subagent stores the call that sent the report: the arguments as JSON, which escapes the text."""
    arguments = {"Message": report, "Recipient": CONV, **({"Note": note} if note is not None else {})}
    return shape_plain(as_json(arguments, style)) + extra


def child_records(base: Path) -> list[dict]:
    path = base / "brain" / CHILD / ".system_generated" / "logs" / "transcript_full.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def set_child_records(base: Path, changes: dict[int, dict]) -> None:
    for path in transcript_files(base, CHILD):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            record.update(changes.get(record["step_index"], {}))
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def sending_record(report: str) -> dict:
    return {"type": "PLANNER_RESPONSE", "content": "", "tool_calls": [{"name": "send_message", "args": {"Message": report, "Recipient": CONV}}]}


def edit_report(monkeypatch, base: Path, old: str, new: str) -> None:
    # The "=" form, because argparse takes a separate value such as "-x" for an option
    run_cli(monkeypatch, base, str(REPORT_STEP), "--subagent-exit", "keep-alive", f"--replace-old={old}", f"--replace-new={new}")


def test_only_the_sending_step_changes_in_the_subagents_database(base_dir, monkeypatch):
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, 1, shape_plain("Worker output: 3 files"))
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))

    edit_report(monkeypatch, base_dir, "Worker", "Helper")

    assert child_steps(base_dir) == {
        0: b"child step",
        1: shape_plain("Worker output: 3 files"),
        SENDING_STEP: sending_payload("Helper finished the analysis"),
    }


def test_text_beside_the_report_in_the_sending_step_stays(base_dir, monkeypatch):
    """The step can hold the search text outside the report, such as in the agent's reasoning."""
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    reasoning = bytes_field(3, b"Worker should report now")
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report, reasoning))

    edit_report(monkeypatch, base_dir, "Worker", "Helper")

    assert child_steps(base_dir)[SENDING_STEP] == sending_payload("Helper finished the analysis", reasoning)


def test_transcripts_change_the_same_step_as_the_database(base_dir, monkeypatch):
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))
    set_child_records(base_dir, {1: {"content": "Worker output: 3 files"}, SENDING_STEP: sending_record(report)})
    before = child_records(base_dir)

    edit_report(monkeypatch, base_dir, "Worker", "Helper")

    expected = [record for record in before if record["step_index"] <= SENDING_STEP]
    expected[SENDING_STEP] = {**expected[SENDING_STEP], **sending_record("Helper finished the analysis")}
    assert child_records(base_dir) == expected
    for path in transcript_files(base_dir, CHILD)[1:]:
        assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == expected


def test_a_sending_step_without_the_report_is_left_alone_with_a_note(base_dir, monkeypatch, capsys):
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, SENDING_STEP, shape_plain("Worker sent something else"))
    set_child_records(base_dir, {SENDING_STEP: {"content": "Worker sent something else"}})
    kept_records = [record for record in child_records(base_dir) if record["step_index"] <= SENDING_STEP]

    edit_report(monkeypatch, base_dir, "Worker", "Helper")

    assert child_steps(base_dir)[SENDING_STEP] == shape_plain("Worker sent something else")
    assert child_records(base_dir) == kept_records
    note = (f"  - Note: step {SENDING_STEP} of subagent {CHILD} does not hold the original report, "
            "so the subagent's own record of sending it was left as it is.")
    assert note in capsys.readouterr().out.splitlines()


REPORTS = [
    pytest.param("Worker finished the analysis", "Worker", "W", "kept", None, id="shorter"),
    pytest.param("Worker finished the analysis", "Worker", "WORKER_MUCH_LONGER_" * 20, "kept", None, id="longer-than-a-byte-length"),
    pytest.param('Line one\nsaid "Worker" \\ done', "Worker", "Helper", "kept", None, id="escaped-in-json"),
    pytest.param("Worker done", "Worker", 'He said "hi"\n\t', "kept", None, id="new-needs-escapes"),
    pytest.param("분석 완료: Worker", "Worker", "작업자", "kept", None, id="non-ascii"),
    pytest.param("분석 완료: Worker", "Worker", "작업자", "ascii", None, id="non-ascii-escaped-to-ascii"),
    pytest.param("Worker done", "Worker", "작업자 <완료> & 끝", "ascii", "é", id="plain-report-in-ascii-json"),
    pytest.param("a <b> & Worker", "Worker", "c <d>", "go", None, id="go-escapes"),
    pytest.param("Worker done", "Worker", "c <d> & e", "go", "<x>", id="plain-report-in-go-json"),
    pytest.param("Worker\x00finished", "Worker", "Helper", "kept", None, id="null-byte"),
    pytest.param("  Worker  ", "Worker", "Helper", "kept", None, id="surrounding-spaces"),
    pytest.param("Worker Worker", "Worker", "Worker Worker", "kept", None, id="new-holds-old"),
    pytest.param("a\\u003cb Worker", "Worker", "Helper", "kept", None, id="literal-escape-text"),
]


@pytest.mark.parametrize("report, old, new, style, note", REPORTS)
def test_the_sending_step_holds_exactly_the_new_report(base_dir, monkeypatch, report, old, new, style, note):
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, 1, shape_plain(report))
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report, style=style, note=note))

    edit_report(monkeypatch, base_dir, old, new)

    expected = sending_payload(report.replace(old, new), style=style, note=note)
    assert child_steps(base_dir) == {0: b"child step", 1: shape_plain(report), SENDING_STEP: expected}


TEXT = st.text(st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=40)
COUNTER = itertools.count()


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(before=st.text(st.characters(blacklist_categories=("Cs",)), max_size=20), old=TEXT,
       after=st.text(st.characters(blacklist_categories=("Cs",)), max_size=20), new=TEXT)
def test_any_report_edit_changes_only_the_report_in_the_sending_step(base_dir, tmp_path, monkeypatch, before, old, after, new):
    report = before + old + after
    session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
    shutil.copytree(base_dir, session)
    set_report(session, report)
    set_step_payload(session, CHILD, 1, shape_plain(old))
    set_step_payload(session, CHILD, SENDING_STEP, sending_payload(report))

    edit_report(monkeypatch, session, old, new)

    assert child_steps(session) == {0: b"child step", 1: shape_plain(old), SENDING_STEP: sending_payload(report.replace(old, new))}


@pytest.mark.parametrize("report", ["1", "-", "Recipient", CONV[:8], "Message"])
def test_a_short_report_changes_only_the_message_in_the_sending_step(base_dir, monkeypatch, report):
    """A short report also appears in the call's other arguments, such as the recipient's ID, which must stay."""
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))

    edit_report(monkeypatch, base_dir, report, "NEW")

    assert child_steps(base_dir)[SENDING_STEP] == sending_payload("NEW")


WHOLE_NEW_REPORT = 'He said "done"\nand left'


@pytest.mark.parametrize("exit_mode", ["keep-alive", "crash", "complete"])
def test_a_whole_new_report_also_becomes_what_the_subagent_sent(base_dir, monkeypatch, exit_mode):
    """Only --replace-old/--replace-new reached the subagent's record, so with --replace-text it still held the old report."""
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, 1, shape_plain(report))
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))
    set_child_records(base_dir, {SENDING_STEP: sending_record(report)})
    sending_before = child_records(base_dir)[SENDING_STEP]

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", exit_mode, f"--replace-text={WHOLE_NEW_REPORT}")

    # The exit notice is the parent's, not something the subagent sent, so it stays out of the subagent's record
    assert child_steps(base_dir) == {0: b"child step", 1: shape_plain(report), SENDING_STEP: sending_payload(WHOLE_NEW_REPORT)}
    assert child_records(base_dir)[SENDING_STEP] == {**sending_before, **sending_record(WHOLE_NEW_REPORT)}


def test_a_new_report_from_a_file_also_becomes_what_the_subagent_sent(base_dir, tmp_path, monkeypatch):
    report = "Worker finished the analysis"
    new_report = tmp_path / "report.txt"
    new_report.write_text("Report from a file\n", encoding="utf-8")
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-file", str(new_report))

    assert child_steps(base_dir)[SENDING_STEP] == sending_payload("Report from a file\n")


@pytest.mark.parametrize("args", [["--subagent-exit", "crash"], ["--subagent-exit", "complete"],
                                  ["--subagent-exit", "keep-alive", "--replace-text=Worker finished the analysis"]])
def test_an_edit_that_leaves_the_report_as_it_was_leaves_what_the_subagent_sent(base_dir, monkeypatch, capsys, args):
    report = "Worker finished the analysis"
    set_report(base_dir, report)
    set_step_payload(base_dir, CHILD, SENDING_STEP, sending_payload(report))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), *args)

    assert child_steps(base_dir)[SENDING_STEP] == sending_payload(report)
    assert [line for line in capsys.readouterr().out.splitlines() if "Note:" in line] == []
