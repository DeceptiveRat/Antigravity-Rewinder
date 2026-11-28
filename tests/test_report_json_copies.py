"""
A subagent report is stored more than once in the parent's step, and one copy can be JSON (the arguments of the call
that sent it). Writing the new report into that copy as plain text broke the JSON whenever the new report held a
quote or a line break, which the crash and complete notices always add, while the old report read the same plain
and escaped. Every copy must hold exactly the new report, each in its own spelling.
"""

import itertools
import json
import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from test_forks import CHILD, CONV, base_dir, bytes_field, int_field, run_cli  # noqa: F401 (base_dir is a fixture)
from test_review_bugs import MESSAGE_ID, set_step_payload, stored_payload

REPORT_STEP = 15
CRASH = "Subagent encountered an unrecoverable exception and terminated unexpectedly."


def as_json(arguments: dict, style: str) -> str:
    if style == "ascii":
        return json.dumps(arguments)
    text = json.dumps(arguments, ensure_ascii=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026") if style == "go" else text


# Text that shows which way a document escapes: an ASCII-only document could have been written either way
EVIDENCE = {"kept": "é", "ascii": "é", "go": "<x>", "none": None}


def report_payload(report: str, style: str = "kept") -> bytes:
    """A report step with the call that sent it: the report as text, and again in the call's JSON arguments."""
    arguments = {"Message": report, "Recipient": CONV}
    if EVIDENCE[style] is not None:
        arguments["Note"] = EVIDENCE[style]
    call = bytes_field(1, b"send_message") + bytes_field(2, as_json(arguments, "kept" if style == "none" else style).encode())
    source = bytes_field(1, bytes_field(1, CHILD.encode()) + int_field(2, 2) + bytes_field(3, call))
    message = bytes_field(1, MESSAGE_ID.encode()) + bytes_field(3, CHILD.encode()) + bytes_field(4, report.encode()) + bytes_field(12, source)
    text = f"[Message] timestamp=2026-10-19T05:10:00Z sender={CHILD} priority=MESSAGE_PRIORITY_HIGH content={report}"
    return bytes_field(114, bytes_field(1, text.encode()) + bytes_field(4, message))


def read_fields(data: bytes) -> list[tuple[int, int, object]]:
    """A plain protobuf reader, independent of the tool's own."""
    fields, offset = [], 0
    while offset < len(data):
        key, offset = read_varint(data, offset)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, offset = read_varint(data, offset)
        elif kind == 2:
            size, offset = read_varint(data, offset)
            value, offset = data[offset:offset + size], offset + size
        else:
            raise AssertionError(f"unexpected wire type {kind}")
        fields.append((number, kind, value))
    return fields


def read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, offset


def field(data: bytes, *path: int) -> bytes:
    for number in path:
        [data] = [value for found, kind, value in read_fields(data) if found == number and kind == 2]
    return data


def stored_arguments(base: Path) -> str:
    return field(stored_payload(base, REPORT_STEP), 114, 4, 12, 1, 3, 2).decode("utf-8")


def crash_report(report: str) -> str:
    return f"{report}\n\n[FATAL ERROR] Worker process terminated unexpectedly: {CRASH}\nSubagent state has been terminated."


def complete_report(report: str) -> str:
    return f"{report}\n\n[TASK COMPLETE] Subagent has completed execution and is now terminated."


@pytest.mark.parametrize("style", ["kept", "ascii", "go"])
@pytest.mark.parametrize("report", ["Worker finished the analysis", 'Worker said "done"\nand stopped', "작업 <완료> & 끝"])
@pytest.mark.parametrize("exit_mode, expected", [("crash", crash_report), ("complete", complete_report)])
def test_every_copy_holds_the_report_with_the_exit_notice(base_dir, monkeypatch, style, report, exit_mode, expected):
    set_step_payload(base_dir, CONV, REPORT_STEP, report_payload(report, style))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", exit_mode)

    assert stored_payload(base_dir, REPORT_STEP) == report_payload(expected(report), style)
    assert json.loads(stored_arguments(base_dir))["Message"] == expected(report)


@pytest.mark.parametrize("style", ["kept", "ascii", "go"])
@pytest.mark.parametrize("old, new", [("Worker", 'Helper "two"'), ("finished", "finished\nearly"), ("the", "a\\b"),
                                      ("analysis", "\x00"), ("Worker", "작업자 <b>")])
def test_a_search_and_replace_keeps_the_json_copy_valid(base_dir, monkeypatch, style, old, new):
    report = "Worker finished the analysis"
    set_step_payload(base_dir, CONV, REPORT_STEP, report_payload(report, style))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", old, "--replace-new", new)

    assert stored_payload(base_dir, REPORT_STEP) == report_payload(report.replace(old, new), style)


@pytest.mark.parametrize("new", ['Helper "two"', "finished\nearly", "작업자 <b> & c", "\x00\x7f"])
def test_a_document_that_shows_no_spelling_still_holds_exactly_the_new_report(base_dir, monkeypatch, new):
    """With only ASCII in it, either spelling is right, but the copy must stay valid and say exactly the new report."""
    report = "Worker finished the analysis"
    set_step_payload(base_dir, CONV, REPORT_STEP, report_payload(report, "none"))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", "Worker", "--replace-new", new)

    assert json.loads(stored_arguments(base_dir)) == {"Message": report.replace("Worker", new), "Recipient": CONV}
    assert field(stored_payload(base_dir, REPORT_STEP), 114, 4, 4).decode("utf-8") == report.replace("Worker", new)


TEXT = st.text(st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=30)
COUNTER = itertools.count()


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(report=TEXT, style=st.sampled_from(["kept", "ascii", "go", "none"]))
def test_any_report_survives_a_crash_notice_in_every_copy(base_dir, tmp_path, monkeypatch, report, style):
    session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
    shutil.copytree(base_dir, session)
    set_step_payload(session, CONV, REPORT_STEP, report_payload(report, style))

    run_cli(monkeypatch, session, str(REPORT_STEP), "--subagent-exit", "crash")

    assert json.loads(stored_arguments(session)) == {"Message": crash_report(report), "Recipient": CONV,
                                                     **({"Note": EVIDENCE[style]} if EVIDENCE[style] else {})}
    assert field(stored_payload(session, REPORT_STEP), 114, 4, 4).decode("utf-8") == crash_report(report)


# A report that is the whole value of another field, such as the tool's name, cannot be told apart from a copy of the
# report, so these are reports that only appear inside other text
SHORT_REPORTS = ["1", "0", "Z", ":", "-", "a", "MESSAGE_PRIORITY_HIGH", CHILD[:8], "content=", "Recipient"]


@pytest.mark.parametrize("style", ["kept", "ascii", "go"])
@pytest.mark.parametrize("report", SHORT_REPORTS)
def test_a_short_report_changes_only_where_it_is_the_report(base_dir, monkeypatch, report, style):
    """A report such as "1" also appears in the timestamp and IDs around it, which were rewritten along with it."""
    set_step_payload(base_dir, CONV, REPORT_STEP, report_payload(report, style))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "crash")

    assert stored_payload(base_dir, REPORT_STEP) == report_payload(crash_report(report), style)


def report_line(report: str) -> str:
    return (f"<SYSTEM_MESSAGE>\n[Message] timestamp=2026-10-19T05:10:00Z sender={CHILD} "
            f"priority=MESSAGE_PRIORITY_HIGH content={report}\n</SYSTEM_MESSAGE>")


@pytest.mark.parametrize("report", SHORT_REPORTS)
def test_a_short_report_changes_only_where_it_is_the_report_in_the_transcripts(base_dir, monkeypatch, report):
    from test_review_bugs import transcript_files

    set_step_payload(base_dir, CONV, REPORT_STEP, report_payload(report))
    for path in transcript_files(base_dir):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] == REPORT_STEP:
                record["content"] = report_line(report)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "crash")

    for path in transcript_files(base_dir):
        records = {json.loads(line)["step_index"]: json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()}
        assert records[REPORT_STEP]["content"] == report_line(crash_report(report))
