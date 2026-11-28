"""
Tests for bugs found by reviewing the rewind engine. Each test names the wrong behaviour it guards against.

The session fixture and the Protobuf encoder are shared with test_forks.py, and every check inspects the real
files and databases a command leaves behind.
"""

import json
import os
import tracemalloc
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from rewinding.Antigravity_Rewind import (
    build_inquiry_answer,
    count_or_truncate_chunks,
    detect_step_info,
    replace_in_result,
)
from rewinding.interceptor import KickstartStripper
from test_forks import (
    CHILD,
    CONV,
    ENTER,
    add_task_logs,
    base_dir,  # noqa: F401 (a fixture)
    block_network,  # noqa: F401 (a fixture, active for every test here)
    bytes_field,
    error_box,
    int_field,
    lineage,
    open_db,
    open_tui,
    originals,
    run_cli,
    run_real_tui,
    run_state,
    snapshot,
    system_message_payload,
    task_logs,
    tool_result_payload,
)

SYSTEM_STEP = 18
TASK_SENDER = f"{CONV}/task-2"
MESSAGE_ID = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"


def set_step_payload(base: Path, conv_id: str, idx: int, payload: bytes) -> None:
    with open_db(base / "conversations" / f"{conv_id}.db") as conn:
        conn.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (payload, idx))


def write_message_file(base: Path, msg_id: str, sender: str, conv_id: str = CONV) -> Path:
    messages = base / "brain" / conv_id / ".system_generated" / "messages"
    messages.mkdir(exist_ok=True)
    path = messages / f"{msg_id}.json"
    path.write_text(json.dumps({"id": msg_id, "sender": sender, "recipient": conv_id, "content": "text"}), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# A system message is never taken for a message from another step
# ---------------------------------------------------------------------------

UNIDENTIFIED_SYSTEM_MESSAGES = [
    pytest.param(int_field(1, 101) + int_field(4, 3) + bytes_field(5, bytes_field(12, b"meta")), id="real-no-message-field"),
    pytest.param(system_message_payload(MESSAGE_ID, "system", "platform notice"), id="real-system-sender"),
    pytest.param(b"", id="empty"),
    pytest.param(b"\x00", id="null-byte"),
    pytest.param(b"\xa2\x07", id="truncated"),
    pytest.param(b"   ", id="whitespace"),
]


@pytest.mark.parametrize("payload", UNIDENTIFIED_SYSTEM_MESSAGES)
@pytest.mark.parametrize("other_sender", [CHILD, TASK_SENDER])
def test_system_message_ignores_message_files_of_other_steps(base_dir, monkeypatch, capsys, payload, other_sender):
    """Any task or subagent message in the session used to turn a plain system message into a report from it."""
    set_step_payload(base_dir, CONV, SYSTEM_STEP, payload)
    write_message_file(base_dir, "ffffffff-ffff-ffff-ffff-ffffffffffff", other_sender)
    before = snapshot(base_dir)

    assert detect_step_info(str(base_dir), CONV, SYSTEM_STEP) == ("system_message", "system")
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, str(SYSTEM_STEP))

    assert exit_info.value.code == 1
    assert capsys.readouterr().err.splitlines()[0] == f"Error: Step {SYSTEM_STEP} is a Platform System Message."
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("sender, expected", [
    (CHILD, ("subagent_report", CHILD)),
    (TASK_SENDER, ("task_notification", TASK_SENDER)),
    ("system", ("system_message", "system")),
    (CONV, ("system_message", "system")),
])
def test_message_without_a_sender_uses_its_own_message_file(base_dir, sender, expected):
    """A message that names its ID but no sender can still be identified from the file with that ID."""
    message = bytes_field(114, bytes_field(4, bytes_field(1, MESSAGE_ID.encode()) + bytes_field(4, b"text")))
    set_step_payload(base_dir, CONV, SYSTEM_STEP, message)
    write_message_file(base_dir, MESSAGE_ID, sender)
    write_message_file(base_dir, "ffffffff-ffff-ffff-ffff-ffffffffffff", CHILD if sender != CHILD else TASK_SENDER)

    assert detect_step_info(str(base_dir), CONV, SYSTEM_STEP) == expected


@pytest.mark.parametrize("content", ["", "not json", "[]", "null", "\x00"])
def test_damaged_own_message_file_leaves_the_step_unidentified(base_dir, content):
    message = bytes_field(114, bytes_field(4, bytes_field(1, MESSAGE_ID.encode())))
    set_step_payload(base_dir, CONV, SYSTEM_STEP, message)
    path = write_message_file(base_dir, MESSAGE_ID, CHILD)
    path.write_text(content, encoding="utf-8")

    assert detect_step_info(str(base_dir), CONV, SYSTEM_STEP) == ("system_message", "system")


# ---------------------------------------------------------------------------
# Chunk folders are one transcript cut into pieces of a fixed size
# ---------------------------------------------------------------------------

CHUNK_SIZE = 102400


def chunk_folder(base: Path, conv_id: str = CONV, name: str = "transcript_full") -> Path:
    return base / "brain" / conv_id / ".system_generated" / "logs" / "chunks" / name


def write_transcript_as_chunks(base: Path, records: list[dict], conv_id: str = CONV) -> bytes:
    """Writes a transcript the way Antigravity does: a piece can start in the middle of a line or a character."""
    data = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")
    logs = base / "brain" / conv_id / ".system_generated" / "logs"
    (logs / "transcript_full.jsonl").write_bytes(data)
    (logs / "transcript.jsonl").write_bytes(data)
    for name in ("transcript_full", "transcript"):
        folder = chunk_folder(base, conv_id, name)
        for old in folder.glob("*.jsonl"):
            old.unlink()
        for number, start in enumerate(range(0, len(data), CHUNK_SIZE)):
            (folder / f"{number:08d}.jsonl").write_bytes(data[start:start + CHUNK_SIZE])
    return data


def assert_chunks_match_transcript(base: Path, conv_id: str = CONV) -> None:
    """The layout found in every real session: the pieces, in order, are exactly the transcript."""
    logs = base / "brain" / conv_id / ".system_generated" / "logs"
    for name in ("transcript_full", "transcript"):
        data = (logs / f"{name}.jsonl").read_bytes()
        files = sorted(chunk_folder(base, conv_id, name).glob("*.jsonl"))
        assert b"".join(path.read_bytes() for path in files) == data
        assert [path.name for path in files] == [f"{i:08d}.jsonl" for i in range((len(data) + CHUNK_SIZE - 1) // CHUNK_SIZE)]
        assert [path.stat().st_size for path in files[:-1]] == [CHUNK_SIZE] * (len(files) - 1)


def long_session_records(base: Path) -> list[dict]:
    """The fixture's transcript, padded with Korean text so that pieces start inside a character."""
    path = base / "brain" / CONV / ".system_generated" / "logs" / "transcript_full.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        record["note"] = "가" * 9000
    return records


def starts_inside_a_character(folder: Path) -> list[str]:
    return [path.name for path in sorted(folder.glob("*.jsonl")) if path.read_bytes()[:1] and path.read_bytes()[0] & 0xC0 == 0x80]


@pytest.mark.parametrize("args, last_kept", [
    (["19"], 18),
    (["16"], 15),
    (["1", "--replace-text", "NEW TEXT"], 2),
    (["3", "--replace-old", "command", "--replace-new", "NEW TEXT"], 4),
    (["11", "--task-status", "failed"], 12),
    (["17", "--task-status", "failed"], 17),
    (["15", "--subagent-exit", "keep-alive", "--replace-text", "NEW TEXT"], 15),
    (["15", "--subagent-exit", "crash"], 16),
])
def test_commands_survive_chunks_split_inside_a_character(base_dir, monkeypatch, args, last_kept):
    """Reading each piece as text crashed partway on real sessions, after the database had already been changed."""
    records = long_session_records(base_dir)
    write_transcript_as_chunks(base_dir, records)
    assert starts_inside_a_character(chunk_folder(base_dir)) != []

    run_cli(monkeypatch, base_dir, *args)

    assert_chunks_match_transcript(base_dir)
    logs = base_dir / "brain" / CONV / ".system_generated" / "logs"
    lines = (logs / "transcript_full.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step_index"] for line in lines] == list(range(last_kept + 1))


def test_fork_survives_chunks_split_inside_a_character(base_dir, monkeypatch):
    write_transcript_as_chunks(base_dir, long_session_records(base_dir))
    before = snapshot(base_dir / "brain" / CONV)

    run_cli(monkeypatch, base_dir, "1", "--replace-text", "NEW TEXT", "--fork", "b")

    [fork_id] = [path.name for path in (base_dir / "brain").iterdir() if path.name not in (CONV, CHILD)]
    assert_chunks_match_transcript(base_dir, fork_id)
    assert snapshot(base_dir / "brain" / CONV) == before


def test_dry_run_with_split_chunks_reports_counts_and_writes_nothing(base_dir, monkeypatch, capsys):
    write_transcript_as_chunks(base_dir, long_session_records(base_dir))
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "19", "--dry-run")

    assert snapshot(base_dir) == before
    expected_kept = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in long_session_records(base_dir)[:19]).encode()
    file_count = len(list(chunk_folder(base_dir).glob("*.jsonl")))
    kept_files = (len(expected_kept) + CHUNK_SIZE - 1) // CHUNK_SIZE
    assert f"[DRY-RUN] Chunks to truncate: 6 lines (delete {(file_count - kept_files) * 2} empty chunk files)" in capsys.readouterr().out.splitlines()


@given(
    sizes=st.lists(st.integers(min_value=0, max_value=30000), min_size=1, max_size=12),
    cut=st.integers(min_value=0, max_value=12),
    character=st.sampled_from(["a", "가", "😀", " ", "\x0b"]),
)
@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_truncating_chunks_keeps_exactly_the_earlier_lines(tmp_path_factory, sizes, cut, character):
    """Metamorphic check against a plain filter of the lines, for any record sizes and split points."""
    folder = tmp_path_factory.mktemp("chunks")
    lines = [json.dumps({"step_index": i, "text": character * size}, ensure_ascii=False) + "\n" for i, size in enumerate(sizes)]
    data = "".join(lines).encode("utf-8")
    for number, start in enumerate(range(0, len(data), CHUNK_SIZE)):
        (folder / f"{number:08d}.jsonl").write_bytes(data[start:start + CHUNK_SIZE])

    removed, deleted = count_or_truncate_chunks(str(folder), cut, dry_run=False)

    kept = "".join(lines[:cut]).encode("utf-8")
    files = sorted(folder.glob("*.jsonl"))
    assert removed == max(0, len(lines) - cut)
    assert b"".join(path.read_bytes() for path in files) == kept
    assert [path.stat().st_size for path in files[:-1]] == [CHUNK_SIZE] * (len(files) - 1)
    assert deleted == (len(data) + CHUNK_SIZE - 1) // CHUNK_SIZE - (len(kept) + CHUNK_SIZE - 1) // CHUNK_SIZE


def test_rewriting_chunks_uses_memory_in_proportion_to_the_transcript(tmp_path):
    """The whole folder is read at once, so its peak memory has to stay a small multiple of the transcript."""
    folder = tmp_path / "chunks"
    folder.mkdir()
    lines = [json.dumps({"step_index": i, "text": "가" * 2000}, ensure_ascii=False) + "\n" for i in range(800)]
    data = "".join(lines).encode("utf-8")
    for number, start in enumerate(range(0, len(data), CHUNK_SIZE)):
        (folder / f"{number:08d}.jsonl").write_bytes(data[start:start + CHUNK_SIZE])

    tracemalloc.start()
    count_or_truncate_chunks(str(folder), 400, dry_run=False)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 8 * len(data)
    assert b"".join(path.read_bytes() for path in sorted(folder.glob("*.jsonl"))) == "".join(lines[:400]).encode("utf-8")


@pytest.mark.parametrize("damage", [b"\xff\xfe broken", b"\x00\x00", b"", b"   \n", b"{\"step_index\": "])
def test_damaged_chunk_bytes_are_kept_rather_than_crashing(tmp_path, damage):
    """A partial line is what Antigravity leaves while writing, so it must survive unchanged."""
    folder = tmp_path / "chunks"
    folder.mkdir()
    good = json.dumps({"step_index": 0}) + "\n"
    (folder / "00000000.jsonl").write_bytes(good.encode() + json.dumps({"step_index": 5}).encode() + b"\n" + damage)

    assert count_or_truncate_chunks(str(folder), 1, dry_run=False) == (1, 0)

    expected = good.encode() + (b"" if not damage.strip() else damage + b"\n")
    assert (folder / "00000000.jsonl").read_bytes() == expected


# ---------------------------------------------------------------------------
# Replacements change the result's text in every real format, and nothing else
# ---------------------------------------------------------------------------

METADATA = bytes_field(5, (
    bytes_field(4, bytes_field(3, b"a note about 1 and the original text"))
    + bytes_field(12, b"aaaaaaaa-1111-1111-1111-aaaaaaaaaaaa")
    + bytes_field(20, bytes_field(1, b"bbbbbbbb-1111-1111-1111-bbbbbbbbbbbb") + bytes_field(4, CONV.encode()))
))
ARGUMENTS = bytes_field(1, bytes_field(1, b"CommandLine") + bytes_field(2, b"cat original 1"))
LABELS = bytes_field(5, b"run 1") + bytes_field(6, b"original") + bytes_field(9, bytes_field(1, b"original 1"))
WRAPPED_TYPE = b"type.googleapis.com/gemini_coder.Step"
OUTPUT_PATH = bytes_field(7, f"/brain/{CONV}/steps/1/output.txt".encode())
ID_IN_TEXT_FIELD = bytes_field(2, bytes_field(1, b"key") + bytes_field(2, b"cccccccc-1111-1111-1111-cccccccccccc"))
NUMBER_NOTE = (
    "The following code has been modified to include a line number before every line, in the format: "
    "<line_number>: <original_line>. Please note that any changes targeting the original code should remove "
    "the line number, colon, and leading space."
)
VIEW_HEAD = f"File Path: `/tmp/original.txt`\nTotal Lines: 12\nShowing lines 10 to 11\n{NUMBER_NOTE}\n"
VIEW_TAIL = "The above content does NOT show the entire file contents."


def result_step(observation: bytes, outside: bytes = b"") -> bytes:
    """A real result: the type and status, metadata, then the call's arguments and the observation in field 140."""
    return int_field(1, 132) + int_field(4, 3) + METADATA + outside + bytes_field(140, ARGUMENTS + bytes_field(2, observation))


def wrapped(inner: bytes) -> bytes:
    """A wrapped copy of the step, with its own metadata."""
    return bytes_field(6, bytes_field(1, WRAPPED_TYPE) + bytes_field(2, METADATA + inner))


def command_record(code: int, output: str) -> bytes:
    """The record in the newest sessions: 1 command, 2 working folder, 3 exit code, 4 output."""
    record = bytes_field(1, b"cat original 1") + bytes_field(2, b"/tmp/original") + int_field(3, code) + bytes_field(4, output.encode())
    return bytes_field(3, LABELS + bytes_field(10, bytes_field(3, record)))


def older_command_record(output: str) -> bytes:
    return wrapped(bytes_field(28, bytes_field(21, bytes_field(1, output.encode()))))


def shape_plain(text: str) -> bytes:
    return result_step(bytes_field(1, text.encode()) + OUTPUT_PATH)


def shape_newest_command(text: str) -> bytes:
    return result_step(bytes_field(1, text.encode()) + command_record(0, text) + OUTPUT_PATH)


def shape_record_only(text: str) -> bytes:
    return result_step(command_record(0, text))


def shape_older_command(text: str) -> bytes:
    return result_step(bytes_field(1, text.encode()) + older_command_record(text) + OUTPUT_PATH)


def shape_search(text: str) -> bytes:
    return result_step(bytes_field(1, text.encode()) + wrapped(bytes_field(42, bytes_field(5, text.encode()))))


RESULT_SHAPES = [
    pytest.param(shape_plain, id="text-only"),
    pytest.param(shape_newest_command, id="newest-command"),
    pytest.param(shape_record_only, id="record-only"),
    pytest.param(shape_older_command, id="older-command"),
    pytest.param(shape_search, id="search"),
]
TOOL_STEPS = [pytest.param(1, 2, id="read"), pytest.param(3, 4, id="command"), pytest.param(5, 6, id="write")]
TIMESTAMPS = "Created At: 2026-10-19T05:10:00Z\nCompleted At: 2026-10-19T05:10:01Z\n\n"


def transcript_files(base: Path, conv_id: str = CONV) -> list[Path]:
    logs = base / "brain" / conv_id / ".system_generated" / "logs"
    return [logs / "transcript_full.jsonl", logs / "transcript.jsonl", *sorted((logs / "chunks").glob("*/*.jsonl"))]


def store_result(base: Path, step: int, payload: bytes, shown_text: str, output_file: str | None = None) -> None:
    """Stores a result, with the text transcripts show for it, and optionally its output file."""
    set_step_payload(base, CONV, step, payload)
    for path in transcript_files(base):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] == step:
                record["content"] = shown_text
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    if output_file is not None:
        folder = base / "brain" / CONV / ".system_generated" / "steps" / str(step)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "output.txt").write_bytes(output_file.encode())


def shown_texts(base: Path, step: int, conv_id: str = CONV) -> list[str]:
    """The result's text in every transcript and chunk file, which all have to agree."""
    return [
        record["content"]
        for path in transcript_files(base, conv_id)
        for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if record["step_index"] == step
    ]


def stored_payload(base: Path, step: int, conv_id: str = CONV) -> bytes:
    with open_db(base / "conversations" / f"{conv_id}.db") as conn:
        return conn.execute("SELECT step_payload FROM steps WHERE idx = ?", (step,)).fetchone()[0]


@pytest.mark.parametrize("call, result", TOOL_STEPS)
@pytest.mark.parametrize("shape", RESULT_SHAPES)
def test_whole_replacement_changes_every_copy_of_the_text(base_dir, monkeypatch, call, result, shape):
    """A result with no 140.2.1 failed outright, and others kept the original in their command record."""
    store_result(base_dir, result, shape("the original text"), TIMESTAMPS + "the original text", "wrapped: the original text")

    run_cli(monkeypatch, base_dir, str(call), "--replace-text", "NEW TEXT")

    assert stored_payload(base_dir, result) == shape("NEW TEXT")
    assert shown_texts(base_dir, result) == [TIMESTAMPS + "NEW TEXT"] * 4


@pytest.mark.parametrize("shape", RESULT_SHAPES)
@pytest.mark.parametrize("search, replacement", [("1", "9"), ("original", "CHANGED"), ("text", "t"), ("a", "bbbbbbbbbbbb")])
def test_search_text_changes_only_the_result_text(base_dir, monkeypatch, shape, search, replacement):
    """A search for "1" used to rewrite the conversation ID, and the arguments and metadata with it."""
    text = "value 1 and the original text"
    store_result(base_dir, 2, shape(text), TIMESTAMPS + text)

    run_cli(monkeypatch, base_dir, "1", "--replace-old", search, "--replace-new", replacement)

    assert stored_payload(base_dir, 2).count(CONV.encode()) == shape(text).count(CONV.encode())
    assert stored_payload(base_dir, 2) == shape(text.replace(search, replacement))
    assert shown_texts(base_dir, 2) == [TIMESTAMPS.replace(search, replacement) + text.replace(search, replacement)] * 4


@pytest.mark.parametrize("search", [CONV, "aaaaaaaa-1111", "CommandLine", "a note about", "gemini_coder", "output.txt"])
def test_text_found_only_outside_the_result_is_reported_as_not_found(base_dir, monkeypatch, capsys, search):
    store_result(base_dir, 2, shape_plain("the visible text"), TIMESTAMPS + "the visible text")
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "1", "--replace-old", search, "--replace-new", "CHANGED")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(f"Could not find '{search}' in step 2, so the replacement was not applied. Nothing was changed.")
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("text", [
    "\n\nabcdefghij",
    "\n\x0babc 12345678",
    "b\x05hello",
    "\x12\x03abc",
    "\n",
    "$" * 36,
])
def test_text_that_parses_as_a_message_is_still_treated_as_text(base_dir, monkeypatch, text):
    """Its length byte used to be recalculated as if it belonged to a nested message, changing a character."""
    store_result(base_dir, 2, shape_plain(text + " tail"), TIMESTAMPS + text + " tail")
    run_cli(monkeypatch, base_dir, "1", "--replace-old", "tail", "--replace-new", "longer tail")
    assert stored_payload(base_dir, 2) == shape_plain(text + " longer tail")


@pytest.mark.parametrize("payload", [
    pytest.param(result_step(LABELS and bytes_field(3, LABELS)), id="labels-but-no-text"),
    pytest.param(int_field(1, 132) + int_field(4, 3) + METADATA, id="metadata-only"),
    pytest.param(result_step(b""), id="empty-observation"),
])
def test_result_without_stored_text_is_refused_and_keeps_its_structure(base_dir, monkeypatch, capsys, payload):
    """The first nested message used to be taken for the text, and was replaced by the new text."""
    store_result(base_dir, 2, payload, TIMESTAMPS + "text only in the transcript")
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "1", "--replace-text", "NEW TEXT")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(
        "Could not find 'text only in the transcript' in step 2, so the replacement was not applied. Nothing was changed."
    )
    assert snapshot(base_dir) == before


@given(
    before=st.text(min_size=0, max_size=30),
    search=st.text(min_size=1, max_size=8),
    after=st.text(min_size=0, max_size=30),
    replacement=st.text(min_size=1, max_size=8),
)
@settings(max_examples=100, deadline=None)
def test_replacing_in_a_result_equals_replacing_in_its_text(before, search, after, replacement):
    """Whatever the text, the step is the same as one built from the replaced text, so no other byte moved."""
    text = before + search + after
    new_payload, count = replace_in_result(shape_newest_command(text), search.encode(), replacement.encode())
    expected = text.replace(search, replacement)
    assert new_payload == shape_newest_command(expected)
    assert count == text.count(search) * 2


# ---------------------------------------------------------------------------
# File views number their lines, which a plain search cannot see through
# ---------------------------------------------------------------------------

def view_text(*lines: str, first: int = 10) -> str:
    return VIEW_HEAD + "".join(f"{first + i}: {line}\n" for i, line in enumerate(lines)) + VIEW_TAIL


def view_shape(text: str, raw: str) -> bytes:
    return result_step(bytes_field(1, text.encode()) + wrapped(bytes_field(14, bytes_field(4, raw.encode()))))


def test_whole_replacement_of_a_file_view_changes_what_the_agent_reads(base_dir, monkeypatch):
    """Only the raw copy used to change, so the numbered text the agent reads kept the original."""
    store_result(base_dir, 2, view_shape(view_text("original one", "original two"), "original one\noriginal two"),
                 TIMESTAMPS + view_text("original one", "original two"))

    run_cli(monkeypatch, base_dir, "1", "--replace-text", "NEW ONE\nNEW TWO\nNEW THREE")

    new_view = view_text("NEW ONE", "NEW TWO", "NEW THREE")
    assert stored_payload(base_dir, 2) == view_shape(new_view, "NEW ONE\nNEW TWO\nNEW THREE")
    assert shown_texts(base_dir, 2) == [TIMESTAMPS + new_view] * 4


@pytest.mark.parametrize("search, replacement, expected_lines", [
    ("original one", "CHANGED", ["CHANGED", "original two"]),
    ("one\noriginal", "A\nB\nC", ["original A", "B", "C two"]),
    ("original one\noriginal two", "ONE LINE", ["ONE LINE"]),
])
def test_search_in_a_file_view_keeps_the_numbering_correct(base_dir, monkeypatch, search, replacement, expected_lines):
    """Text across lines was not found in the numbered copy, and the transcript was replaced by the search result."""
    raw = "original one\noriginal two"
    store_result(base_dir, 2, view_shape(view_text("original one", "original two"), raw), TIMESTAMPS + view_text("original one", "original two"))

    run_cli(monkeypatch, base_dir, "1", "--replace-old", search, "--replace-new", replacement)

    new_view = view_text(*expected_lines)
    assert stored_payload(base_dir, 2) == view_shape(new_view, raw.replace(search, replacement))
    assert shown_texts(base_dir, 2) == [TIMESTAMPS + new_view] * 4


# ---------------------------------------------------------------------------
# Simulated errors follow the format of the session's real results
# ---------------------------------------------------------------------------

NEW_FORMAT = "Command exited with code 0.\n\nCommand output:\nall good\n"
OLD_FORMAT = "\nThe command exited with code 0.\nOutput:\nall good\r\n\n"


@pytest.mark.parametrize("options, code, output", [
    (["--simulate-error", "3", "--error-output", "disk full"], 3, "disk full"),
    (["--simulate-error", "7"], 7, ""),
    (["--simulate-error"], 1, ""),
    (["--simulate-error", "2:not found"], 2, "not found"),
])
def test_simulated_error_on_the_newest_format(base_dir, monkeypatch, options, code, output):
    """The record kept exit code 0 and the real output, and the wording differed from every other result."""
    store_result(base_dir, 4, result_step(bytes_field(1, NEW_FORMAT.encode()) + command_record(0, "all good") + OUTPUT_PATH), TIMESTAMPS + NEW_FORMAT, NEW_FORMAT)

    run_cli(monkeypatch, base_dir, "3", *options)

    first_line = f"Command exited with code {code}."
    text = f"{first_line}\n\nCommand output:\n{output}\n" if output else f"{first_line}\n"
    assert stored_payload(base_dir, 4) == result_step(bytes_field(1, text.encode()) + command_record(code, output) + OUTPUT_PATH)
    assert shown_texts(base_dir, 4) == [TIMESTAMPS + text.strip()] * 4


def test_simulated_error_when_only_the_record_holds_the_output(base_dir, monkeypatch):
    """This format had no text field to rewrite, so the command stopped with an error."""
    store_result(base_dir, 4, result_step(command_record(0, "all good")), TIMESTAMPS + NEW_FORMAT, NEW_FORMAT)

    run_cli(monkeypatch, base_dir, "3", "--simulate-error", "3", "--error-output", "disk full")

    assert stored_payload(base_dir, 4) == result_step(command_record(3, "disk full"))


def test_simulated_error_keeps_the_older_format(base_dir, monkeypatch):
    original = result_step(bytes_field(1, OLD_FORMAT.encode()) + older_command_record("all good\r\n") + OUTPUT_PATH)
    store_result(base_dir, 4, original, TIMESTAMPS + OLD_FORMAT, OLD_FORMAT)

    run_cli(monkeypatch, base_dir, "3", "--simulate-error", "3", "--error-output", "disk full")

    new_text = "\nThe command exited with code 3.\nOutput:\ndisk full\r\n\n"
    record = wrapped(bytes_field(28, bytes_field(21, bytes_field(1, b"disk full\r\n")) + int_field(6, 3) + int_field(11, 1)))
    assert stored_payload(base_dir, 4) == result_step(bytes_field(1, new_text.encode()) + record + OUTPUT_PATH)


# ---------------------------------------------------------------------------
# Changing a subagent's report keeps its stored history readable
# ---------------------------------------------------------------------------

REPORT_STEP = 15


def child_steps(base: Path) -> dict[int, bytes]:
    with open_db(base / "conversations" / f"{CHILD}.db") as conn:
        return dict(conn.execute("SELECT idx, step_payload FROM steps ORDER BY idx"))


@pytest.mark.parametrize("old, new", [("Worker", "WORKER_MUCH_LONGER"), ("Worker", "W"), ("analysis", "한글 분석")])
def test_changing_a_report_keeps_child_steps_readable(base_dir, monkeypatch, old, new):
    """Bytes were swapped without fixing the length before them, which made the steps unreadable."""
    text = f"{old} finished early"
    set_step_payload(base_dir, CHILD, 1, shape_plain(text))
    report = f"{old} finished the analysis"
    set_step_payload(base_dir, CHILD, 2, shape_plain(report))
    set_step_payload(base_dir, CONV, REPORT_STEP, system_message_payload(MESSAGE_ID, CHILD, report, child_step=2))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", old, "--replace-new", new)

    # Step 2 sent the report and changes with it. Step 1 is what the subagent saw, which the edit leaves alone.
    assert child_steps(base_dir) == {0: b"child step", 1: shape_plain(text), 2: shape_plain(report.replace(old, new))}


def test_changing_a_report_leaves_child_metadata_alone(base_dir, monkeypatch):
    """A search for "1" must not rewrite the IDs in the child's stored steps."""
    set_step_payload(base_dir, CHILD, 2, shape_plain("report 1"))
    set_step_payload(base_dir, CONV, REPORT_STEP, system_message_payload(MESSAGE_ID, CHILD, "report 1", child_step=2))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", "1", "--replace-new", "9")

    assert child_steps(base_dir)[2] == shape_plain("report 9")


@pytest.mark.parametrize("damage", [b"not a database at all", b"\x00" * 200])
def test_damaged_child_database_stops_before_anything_changes(base_dir, monkeypatch, capsys, damage):
    """The failure used to be hidden, so the parent reported success with the child left as it was."""
    (base_dir / "conversations" / f"{CHILD}.db").write_bytes(damage)
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "crash")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box("file is not a database")
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("old, new", [
    ("Worker", "WorkerWorker"),
    ("a", "aa"),
    ("the", "the the"),
])
def test_report_replacement_is_applied_once(base_dir, monkeypatch, old, new):
    """When the new text held the old text, a second pass replaced it again, so the agent read something else."""
    report = "Worker finished the analysis"
    set_step_payload(base_dir, CONV, REPORT_STEP, system_message_payload(MESSAGE_ID, CHILD, report, child_step=2))

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", old, "--replace-new", new)

    expected = report.replace(old, new)
    assert stored_payload(base_dir, REPORT_STEP) == system_message_payload(MESSAGE_ID, CHILD, expected, child_step=2)


@pytest.mark.parametrize("search", [CHILD[:8], MESSAGE_ID[:8], "MESSAGE_PRIORITY", "timestamp"])
def test_report_search_text_outside_the_report_is_not_found(base_dir, monkeypatch, capsys, search):
    """Text that only appeared in the message's IDs or header passed the check, and nothing was changed."""
    set_step_payload(base_dir, CONV, REPORT_STEP, system_message_payload(MESSAGE_ID, CHILD, "Worker report", child_step=2))
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-old", search, "--replace-new", "CHANGED")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(f"Target string '{search}' not found in Step {REPORT_STEP} subagent report.")
    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# Half of a replacement is refused before anything changes
# ---------------------------------------------------------------------------

HALF_REPLACEMENTS = [
    pytest.param(["--replace-old", "Worker"], "empty", id="old-only"),
    pytest.param(["--replace-old", "Worker", "--replace-new", ""], "empty", id="old-with-empty-new"),
    pytest.param(["--replace-new", "X"], "no-search", id="new-only"),
]
STEPS_WITH_HALF_REPLACEMENT_BUG = [
    pytest.param("17", [], 17, id="task-notification"),
    pytest.param("11", [], 12, id="manage-task"),
    pytest.param("15", ["--subagent-exit", "keep-alive"], 15, id="report-keep-alive"),
    pytest.param("15", ["--subagent-exit", "crash"], 15, id="report-crash"),
    pytest.param("15", ["--subagent-exit", "complete"], 15, id="report-complete"),
]


def half_replacement_error(kind: str, step: int) -> str:
    if kind == "empty":
        return f"The replacement text is empty, so step {step} would not change. Nothing was changed."
    return "--replace-new needs --replace-old, the text to search for. Nothing was changed."


@pytest.mark.parametrize("step, extra, shown_step", STEPS_WITH_HALF_REPLACEMENT_BUG)
@pytest.mark.parametrize("options, kind", HALF_REPLACEMENTS)
@pytest.mark.parametrize("fork", [[], ["--fork", "b"]], ids=["in-place", "fork"])
def test_half_a_replacement_is_refused(base_dir, monkeypatch, capsys, step, extra, shown_step, options, kind, fork):
    """These deleted later steps and reported success, and --replace-old alone turned a failed task into a success."""
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, step, *extra, *options, *fork)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(half_replacement_error(kind, shown_step))
    assert snapshot(base_dir) == before


def test_failed_task_is_not_rewritten_as_a_success(base_dir, monkeypatch, capsys):
    """The exact case found by the review: a search text alone produced "exited with code 0"."""
    failed = f'Task id "{TASK_SENDER}" finished with result:\n\nThe command exited with code 7.'
    original = system_message_payload(MESSAGE_ID, TASK_SENDER, failed)
    set_step_payload(base_dir, CONV, 17, original)

    with pytest.raises(SystemExit):
        run_cli(monkeypatch, base_dir, "17", "--replace-old", "foo")

    assert stored_payload(base_dir, 17) == original


# ---------------------------------------------------------------------------
# Task-finished messages say what was asked, and keep the rest of the step
# ---------------------------------------------------------------------------

def read_fields(data: bytes) -> dict[int, bytes]:
    """A minimal Protobuf reader, independent of the code under test. Keeps the last value of each field."""
    fields = {}
    position = 0

    def read_varint() -> int:
        nonlocal position
        value = shift = 0
        while True:
            byte = data[position]
            position += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    while position < len(data):
        tag = read_varint()
        if tag & 7 == 2:
            length = read_varint()
            fields[tag >> 3] = data[position:position + length]
            position += length
        else:
            fields[tag >> 3] = read_varint()
    return fields


def message_parts(payload: bytes) -> tuple[bytes, bytes, str]:
    """Returns the ID, sender and text held at field 114.4 of a stored message."""
    message = read_fields(read_fields(payload)[114])[4]
    parts = read_fields(message)
    return parts[1], parts[3], parts[4].decode("utf-8")


def notification_text(base: Path, step: int) -> str:
    return message_parts(stored_payload(base, step))[2]


@pytest.mark.parametrize("options, expected", [
    (["--task-status", "running"], f'Task id "{CONV}/task-4" is currently running.'),
    (["--task-status", "RUNNING"], f'Task id "{CONV}/task-4" is currently running.'),
    (["--task-status", "running", "--task-exit-code", "3"], f'Task id "{CONV}/task-4" is currently running.'),
    (["--task-status", "finished"], f'Task id "{CONV}/task-4" finished with result:\n\nThe command exited with code 0.'),
    (["--task-status", "failed"], f'Task id "{CONV}/task-4" finished with result:\n\nThe command exited with code 1.'),
    (["--task-status", "failed", "--task-exit-code", "5"], f'Task id "{CONV}/task-4" finished with result:\n\nThe command exited with code 5.'),
    (["--task-exit-code", "0"], f'Task id "{CONV}/task-4" finished with result:\n\nThe command exited with code 0.'),
    (["--task-status", "cancelled"], f'Task id "{CONV}/task-4" has been cancelled by the user.'),
])
def test_task_status_is_worded_as_asked(base_dir, monkeypatch, options, expected):
    """"running" used to be written as a task that had exited with code 1."""
    run_cli(monkeypatch, base_dir, "17", *options)
    assert notification_text(base_dir, 17) == expected
UNKNOWN_FIELD = bytes_field(77, b"a field this tool does not know")
HEADER = "[Message] timestamp=2026-10-19T05:10:00Z sender={} priority=MESSAGE_PRIORITY_HIGH content={}"


def real_notification(content: str) -> bytes:
    """A real message: step metadata, three copies of the text, and fields this tool has no use for."""
    message = (bytes_field(1, MESSAGE_ID.encode()) + bytes_field(2, CONV.encode()) + bytes_field(3, TASK_SENDER.encode())
               + bytes_field(4, content.encode()) + int_field(5, 1) + UNKNOWN_FIELD)
    render = bytes_field(1, b"System Message") + bytes_field(10, bytes_field(1, content.encode())) + UNKNOWN_FIELD
    details = bytes_field(1, HEADER.format(TASK_SENDER, content).encode()) + bytes_field(2, render) + bytes_field(4, message)
    return int_field(1, 101) + int_field(4, 3) + METADATA + bytes_field(114, details) + UNKNOWN_FIELD


@pytest.mark.parametrize("options, expected", [
    (["--replace-text", "NEW MESSAGE"], "NEW MESSAGE"),
    (["--replace-old", "original", "--replace-new", "CHANGED"], "the CHANGED message"),
    (["--task-status", "running"], f'Task id "{TASK_SENDER}" is currently running.'),
])
def test_editing_a_notification_changes_only_its_text(base_dir, monkeypatch, options, expected):
    """The step was rebuilt from scratch, which replaced its timestamps and IDs and dropped fields."""
    set_step_payload(base_dir, CONV, 17, real_notification("the original message"))

    run_cli(monkeypatch, base_dir, "17", *options)

    assert stored_payload(base_dir, 17) == real_notification(expected)


def test_notification_log_option_alone_leaves_the_step_exactly_as_it_was(base_dir, monkeypatch):
    """The step was rebuilt here too, although the option is only about the log."""
    add_task_logs(base_dir)
    original = real_notification("the original message")
    set_step_payload(base_dir, CONV, 17, original)

    run_cli(monkeypatch, base_dir, "17", "--task-output", "task-4=partial", "--keep-task-log")

    assert stored_payload(base_dir, 17) == original


def test_notification_without_stored_text_is_still_written(base_dir, monkeypatch):
    """A real message can have no text in the database, so there is nothing to edit in place."""
    bare = int_field(1, 101) + int_field(4, 3) + METADATA
    shown = f"<SYSTEM_MESSAGE>\n{HEADER.format(f'{CONV}/task-4', 'old message')}\n</SYSTEM_MESSAGE>"
    store_result(base_dir, 17, bare, shown)

    run_cli(monkeypatch, base_dir, "17", "--replace-text", "NEW MESSAGE")

    message_id, sender, text = message_parts(stored_payload(base_dir, 17))
    assert (sender, text) == (f"{CONV}/task-4".encode(), "NEW MESSAGE")
    assert len(message_id) == 36


# ---------------------------------------------------------------------------
# Output files only change when the result's text is really in them
# ---------------------------------------------------------------------------

def output_file(base: Path, step: int) -> Path:
    return base / "brain" / CONV / ".system_generated" / "steps" / str(step) / "output.txt"


def test_partial_replacement_does_not_create_an_output_file(base_dir, monkeypatch):
    """A new output.txt held only the snippet, which a later whole replacement then took for the whole result."""
    store_result(base_dir, 2, shape_plain("ORIGINAL FILE TEXT"), TIMESTAMPS + "ORIGINAL FILE TEXT")

    run_cli(monkeypatch, base_dir, "1", "--replace-old", "ORIGINAL", "--replace-new", "CHANGED")

    assert not output_file(base_dir, 2).exists()
    assert stored_payload(base_dir, 2) == shape_plain("CHANGED FILE TEXT")


def test_whole_replacement_after_a_partial_one_leaves_nothing_behind(base_dir, monkeypatch):
    """The exact sequence from the review, which ended in WHOLE NEW RESULT FILE TEXT."""
    store_result(base_dir, 2, shape_plain("ORIGINAL FILE TEXT"), TIMESTAMPS + "ORIGINAL FILE TEXT")

    run_cli(monkeypatch, base_dir, "1", "--replace-old", "ORIGINAL", "--replace-new", "CHANGED")
    run_cli(monkeypatch, base_dir, "1", "--replace-text", "WHOLE NEW RESULT")

    assert stored_payload(base_dir, 2) == shape_plain("WHOLE NEW RESULT")
    assert shown_texts(base_dir, 2) == [TIMESTAMPS + "WHOLE NEW RESULT"] * 4


@pytest.mark.parametrize("output", ["unrelated output", "", "ORIGINAL only partly", "  \n"])
def test_partial_replacement_leaves_a_differing_output_file_alone(base_dir, monkeypatch, output):
    """A file that did not hold the search text was overwritten with only the new snippet."""
    store_result(base_dir, 2, shape_plain("SEARCHED FILE TEXT"), TIMESTAMPS + "SEARCHED FILE TEXT", output)

    run_cli(monkeypatch, base_dir, "1", "--replace-old", "SEARCHED", "--replace-new", "CHANGED")

    assert output_file(base_dir, 2).read_bytes() == output.encode()


def test_partial_replacement_updates_an_output_file_holding_the_text(base_dir, monkeypatch):
    store_result(base_dir, 2, shape_plain("line one\r\nline two\r\n"), TIMESTAMPS + "line one\r\nline two\r\n", "line one\r\nline two\r\n")

    run_cli(monkeypatch, base_dir, "1", "--replace-old", "two", "--replace-new", "2")

    assert output_file(base_dir, 2).read_bytes() == b"line one\r\nline 2\r\n"


@pytest.mark.parametrize("existing", [None, "stale text that differs", ""])
def test_whole_replacement_writes_the_output_file(base_dir, monkeypatch, existing):
    store_result(base_dir, 2, shape_plain("ORIGINAL"), TIMESTAMPS + "ORIGINAL", existing)
    output_file(base_dir, 2).parent.parent.mkdir(parents=True, exist_ok=True)

    run_cli(monkeypatch, base_dir, "1", "--replace-text", "WHOLE NEW RESULT")

    assert output_file(base_dir, 2).read_bytes() == b"WHOLE NEW RESULT"


def test_dry_run_counts_only_the_files_it_would_change(base_dir, monkeypatch, capsys):
    store_result(base_dir, 2, shape_plain("SEARCHED"), TIMESTAMPS + "SEARCHED", "unrelated output")
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "1", "--replace-old", "SEARCHED", "--replace-new", "CHANGED", "--dry-run")

    assert "Step artifact files to update" not in capsys.readouterr().out
    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# A background launch is recognised by how its result starts, not by mentions of one
# ---------------------------------------------------------------------------

LOGS_ALL = {"task-2": "TASK 2 FINAL OUTPUT\n", "task-4": "TASK 4 FINAL OUTPUT\n"}
LOGS_WITHOUT_TASK_2 = {"task-4": "TASK 4 FINAL OUTPUT\n"}
LAUNCH_LINE = f"Tool is running as a background task with task id: {CONV}/task-2\nTask Description: pytest"
CREATED_ONLY = "Created At: 2026-10-19T05:10:00Z\n"
MARKER_148 = bytes_field(148, bytes_field(1, f"{CONV}/task-2".encode()) + bytes_field(4, b"pytest"))


@pytest.mark.parametrize("shown", [
    pytest.param(TIMESTAMPS + "Notes: read about a background task in task-2", id="mention"),
    pytest.param(TIMESTAMPS + "Command exited with code 0.\n\nCommand output:\nThe word task-2 and background task\n", id="in-output"),
    pytest.param(TIMESTAMPS + f"Command exited with code 0.\n\nCommand output:\n{LAUNCH_LINE}\n", id="launch-text-in-output"),
    pytest.param(TIMESTAMPS + f"grep found: {LAUNCH_LINE}", id="launch-text-mid-line"),
])
def test_output_mentioning_a_background_task_keeps_its_log(base_dir, monkeypatch, shown):
    """A phrase anywhere in the result counted as a launch, which deleted the log, even with --keep-task-log."""
    add_task_logs(base_dir)
    store_result(base_dir, 4, shape_plain(shown), shown)

    run_cli(monkeypatch, base_dir, "3", "--simulate-error", "1", "--keep-task-log")

    assert task_logs(base_dir, CONV) == LOGS_ALL


@pytest.mark.parametrize("payload, shown", [
    pytest.param(shape_plain("started"), CREATED_ONLY + LAUNCH_LINE, id="real-without-marker"),
    pytest.param(result_step(bytes_field(1, b"started"), MARKER_148), CREATED_ONLY + LAUNCH_LINE, id="real-with-marker"),
    pytest.param(result_step(bytes_field(1, b"started"), MARKER_148), "started task-2", id="marker-and-text-mismatch"),
])
def test_simulated_error_on_a_real_launch_removes_its_log(base_dir, monkeypatch, payload, shown):
    """97 of 128 real launches have no marker and no phrase in the database, so they went unnoticed."""
    add_task_logs(base_dir)
    store_result(base_dir, 4, payload, shown)

    run_cli(monkeypatch, base_dir, "3", "--simulate-error", "1", "--keep-task-log")

    assert task_logs(base_dir, CONV) == LOGS_WITHOUT_TASK_2


def test_simulated_error_on_a_launch_is_shown_as_a_finished_result(base_dir, monkeypatch):
    add_task_logs(base_dir)
    store_result(base_dir, 4, shape_plain("started"), CREATED_ONLY + LAUNCH_LINE)

    run_cli(monkeypatch, base_dir, "3", "--simulate-error", "1", "--keep-task-log")

    created = "2026-10-19T05:10:00Z"
    finished = f"Created At: {created}\nCompleted At: {created}\n\nThe command exited with code 1.\n"
    assert shown_texts(base_dir, 4) == [finished] * 4


# ---------------------------------------------------------------------------
# The kickstart proxy removes the kickstart, and leaves real content alone
# ---------------------------------------------------------------------------

TOKEN = "__AGY_KICKSTART__"
NOTICE = "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n<SYSTEM_MESSAGE>\n[Notice] stopped\n</SYSTEM_MESSAGE>"


class ProxyRequest:
    method = "POST"
    path = "/v1/models/gemini:generateContent"

    def __init__(self, body: dict):
        self.body = json.dumps(body)

    def get_text(self) -> str:
        return self.body

    def set_text(self, text: str) -> None:
        self.body = text


class ProxyFlow:
    """What mitmproxy hands the addon: a request that can be read and rewritten."""

    def __init__(self, contents: list):
        self.request = ProxyRequest({"contents": contents})


def text_turn(role: str, text: str) -> dict:
    return {"role": role, "parts": [{"text": text}]}


def after_proxy(monkeypatch, tmp_path, contents: list) -> list:
    """Runs the addon with no token file in the way, and returns the turns it would send on."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("AGY_KICKSTART_TOKEN", raising=False)
    flow = ProxyFlow(contents)
    KickstartStripper().request(flow)
    return json.loads(flow.request.get_text())["contents"]


def test_proxy_keeps_a_model_reply_that_quotes_the_token(monkeypatch, tmp_path):
    """Any role counted, so the model's own answer was dropped from what it was told it had said."""
    turns = [text_turn("user", "What is the phrase?"), text_turn("model", f"The phrase is {TOKEN}."), text_turn("user", "Thanks.")]
    assert after_proxy(monkeypatch, tmp_path, turns) == turns


def test_proxy_removes_every_kickstart_in_the_history(monkeypatch, tmp_path):
    """The search stopped at the newest one, so an older kickstart reached the model."""
    turns = [
        text_turn("user", "Real task"),
        text_turn("user", TOKEN),
        text_turn("model", "First answer"),
        text_turn("user", TOKEN),
        text_turn("model", "Second answer"),
    ]
    assert after_proxy(monkeypatch, tmp_path, turns) == [turns[0], turns[2], turns[4]]


@pytest.mark.parametrize("prompt", [
    "What does [Notice] mean in this log?",
    "Why is <SYSTEM_MESSAGE> in the transcript?",
    "Explain this line: [Message] timestamp=2026-10-19",
])
def test_proxy_keeps_a_real_prompt_that_mentions_a_marker(monkeypatch, tmp_path, prompt):
    """A marker anywhere in the next turn marked it as a system notice, which deleted the prompt."""
    turns = [text_turn("user", "Real task"), text_turn("user", TOKEN), text_turn("user", prompt)]
    assert after_proxy(monkeypatch, tmp_path, turns) == [turns[0], turns[2]]


@pytest.mark.parametrize("notice", [NOTICE, "<SYSTEM_MESSAGE>\n[Notice] stopped", "[Notice] stopped", "  [Message] timestamp=2026", "\n" + NOTICE])
def test_proxy_removes_the_system_notice_after_a_kickstart(monkeypatch, tmp_path, notice):
    """Every system message in the real sessions checked starts with the first of these."""
    turns = [text_turn("user", "Real task"), text_turn("user", TOKEN), text_turn("user", notice), text_turn("model", "Answer")]
    assert after_proxy(monkeypatch, tmp_path, turns) == [turns[0], turns[3]]


@pytest.mark.parametrize("contents", [
    pytest.param([], id="empty"),
    pytest.param([{"role": "user", "parts": []}], id="no-parts"),
    pytest.param([{"role": "user"}], id="missing-parts"),
    pytest.param([{"parts": [{"text": "no role"}]}], id="no-role"),
    pytest.param([{"role": "user", "parts": [{"functionResponse": {"name": "x"}}]}], id="tool-result"),
    pytest.param([{"role": "user", "parts": [{"text": ""}]}], id="empty-text"),
    pytest.param([{"role": "user", "parts": [{"text": "\x00"}]}], id="null-byte"),
])
def test_proxy_passes_requests_without_a_kickstart_through_unchanged(monkeypatch, tmp_path, contents):
    assert after_proxy(monkeypatch, tmp_path, contents) == contents


# ---------------------------------------------------------------------------
# The TUI text box cancels rather than silently dropping what was typed
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("typed", ["한글", "abc한글", "한글abc", "é"])
@pytest.mark.parametrize("key, step_keys", [("i", ["j"]), ("f", ["j"])], ids=["intervene", "fork"])
def test_text_box_cancels_on_text_it_cannot_accept(base_dir, typed, key, step_keys):
    """The keys were dropped, so an empty search text arrived, which means "replace the whole result"."""
    before = snapshot(base_dir)

    exit_code, output = run_real_tui(base_dir, 24, 100, [*step_keys, key, typed, ENTER])

    assert exit_code == 0
    assert "Traceback" not in output
    assert "only accepts plain ASCII" in output
    assert snapshot(base_dir) == before


@pytest.mark.slow
def test_text_box_still_accepts_plain_ascii(base_dir):
    exit_code, _ = run_real_tui(base_dir, 24, 100, ["j", "i", "ORIGINAL", ENTER, "CHANGED", ENTER])

    assert exit_code == 0
    assert stored_payload(base_dir, 2) == tool_result_payload("CHANGED FILE TEXT")


# ---------------------------------------------------------------------------
# Answers to ask_question are what was typed, or refused
# ---------------------------------------------------------------------------

ONE_QUESTION = [{"question": "Pick", "options": [{"label": "One"}, {"label": "Two"}, {"label": "Three"}], "is_multi_select": True}]
ONE_SINGLE_CHOICE = [{"question": "Pick", "options": [{"label": "One"}, {"label": "Two"}, {"label": "Three"}]}]
TWO_QUESTIONS = ONE_QUESTION + [{"question": "Again", "options": [{"label": "Yes"}, {"label": "No"}], "is_multi_select": True}]


@pytest.mark.parametrize("questions, spec, expected", [
    (ONE_QUESTION, "1,3", "A1: One, Three"),
    (ONE_QUESTION, "1=1,3", "A1: One, Three"),
    (ONE_QUESTION, "Q1=1,3", "A1: One, Three"),
    (ONE_QUESTION, "q1 = 1, 3", "A1: One, Three"),
    (ONE_QUESTION, "Two", "A1: Two"),
    (ONE_SINGLE_CHOICE, "1=2", "A1: Two"),
    (TWO_QUESTIONS, "1=1,3,2=2", "A1: One, Three\nA2: No"),
    (TWO_QUESTIONS, "2=1,2,1=3", "A1: Three\nA2: Yes, No"),
    (TWO_QUESTIONS, "2,1", "A1: Two\nA2: Yes"),
])
def test_choice_selects_exactly_what_was_given(questions, spec, expected):
    """1=1,3 used to select only option 1, without saying so."""
    assert build_inquiry_answer(questions, choice_spec=spec)[0] == expected


@pytest.mark.parametrize("questions, spec, message", [
    (ONE_QUESTION, "2=1", "Question 2 does not exist: this step has 1 question(s)."),
    (ONE_QUESTION, "1=1,2=3", "Question 2 does not exist: this step has 1 question(s)."),
    (ONE_QUESTION, "0=1", "Question 0 does not exist: this step has 1 question(s)."),
    (TWO_QUESTIONS, "1=1", "No choice or write-in specified for Question 2 ('Again')."),
    (ONE_QUESTION, "1=", "No choice given for Question 1."),
    (ONE_QUESTION, "1= , ", "No choice given for Question 1."),
    (ONE_QUESTION, " ", "No choice given for Question 1."),
    (ONE_QUESTION, "1=99", "Choice index 99 is out of range for Question 1 (available options: 1 to 3)."),
    (ONE_QUESTION, "1=-1", "Choice index -1 is out of range for Question 1 (available options: 1 to 3)."),
    (ONE_QUESTION, "nonsense", "Invalid choice 'nonsense' for Question 1. Must be a 1-based index (1 to 3)."),
    (ONE_SINGLE_CHOICE, "1=1,3", "Question 1 does not allow multi-select (got multiple choices: 1,3)."),
])
def test_choice_that_cannot_be_applied_is_refused(questions, spec, message):
    with pytest.raises(ValueError) as error:
        build_inquiry_answer(questions, choice_spec=spec)
    assert str(error.value) == message


@pytest.mark.parametrize("questions, spec, expected", [
    (ONE_QUESTION, "hello, world", "A1: hello, world"),
    (ONE_QUESTION, "1=hello, world", "A1: hello, world"),
    (ONE_QUESTION, 'Q1="hello, world"', "A1: hello, world"),
    (ONE_QUESTION, "1='it is, really'", "A1: it is, really"),
    (ONE_QUESTION, "1=a=b", "A1: a=b"),
    (ONE_QUESTION, "1=first\nsecond", "A1: first\nsecond"),
    (TWO_QUESTIONS, "1=one, more,2=two", "A1: one, more\nA2: two"),
    (TWO_QUESTIONS, '1="one, 2=not a key",2=two', "A1: one, 2=not a key\nA2: two"),
    (TWO_QUESTIONS, '1="one" 2="two"', "A1: one\nA2: two"),
])
def test_write_in_keeps_the_whole_answer(questions, spec, expected):
    """1=hello, world used to store only hello."""
    assert build_inquiry_answer(questions, write_in_spec=spec)[0] == expected


def test_write_in_for_a_question_that_does_not_exist_is_refused():
    with pytest.raises(ValueError) as error:
        build_inquiry_answer(TWO_QUESTIONS, write_in_spec="1=one,3=three")
    assert str(error.value) == "Question 3 does not exist: this step has 2 question(s)."


def test_write_in_that_only_looks_like_a_number_is_the_answer_on_a_single_question():
    """With one question there is no other question to name, so this text can only be the answer."""
    assert build_inquiry_answer(ONE_QUESTION, write_in_spec="2=answer")[0] == "A1: 2=answer"


@given(st.lists(st.sampled_from(["1", "2", "3"]), min_size=1, max_size=3, unique=True))
def test_every_multi_select_choice_is_kept_in_mapped_form(selection):
    """Metamorphic check: the mapped and plain forms name the same options."""
    plain = ",".join(selection)
    assert build_inquiry_answer(ONE_QUESTION, choice_spec=f"1={plain}")[0] == build_inquiry_answer(ONE_QUESTION, choice_spec=plain)[0]


# ---------------------------------------------------------------------------
# The TUI's rewind keys follow the same rules as the command line
# ---------------------------------------------------------------------------

def press(monkeypatch, base: Path, cursor: int, key: str):
    app, _, confirms = open_tui(monkeypatch, base, cursor, clear_logs=True)
    app.handle_input_char(ord(key))
    return app, confirms


@pytest.mark.parametrize("key, step, message", [
    ("r", 2, "Cannot rewind to a tool result; select the tool call at step 1."),
    ("b", 2, "Cannot rewind to a tool result; select the tool call at step 1."),
    ("r", 15, "Cannot rewind to step 15: subagent_report steps cannot be rewound to."),
    ("b", 15, "Cannot rewind to step 15: subagent_report steps cannot be rewound to."),
    ("r", 17, "Cannot rewind to step 17: task_notification steps cannot be rewound to."),
    ("r", 18, "Cannot rewind to step 18: system_message steps cannot be rewound to."),
    ("b", 18, "Cannot rewind to step 18: system_message steps cannot be rewound to."),
    ("b", 0, "Cannot rewind before a response at step 0: it is a prompt. Use R to remove it."),
    ("b", 19, "Cannot rewind before a response at step 19: it is a prompt. Use R to remove it."),
])
def test_rewind_keys_refuse_steps_the_command_line_refuses(base_dir, monkeypatch, key, step, message):
    """R left a tool call with no result, and B deleted a prompt and marked the session as running."""
    before = snapshot(base_dir)

    app, confirms = press(monkeypatch, base_dir, step, key)

    assert app.status_msg == message
    assert confirms == []
    assert snapshot(base_dir) == before


@pytest.mark.parametrize("key, step, status", [
    ("r", 0, "Rewound to step 0 successfully."),
    ("r", 19, "Rewound to step 19 successfully."),
    ("r", 16, "Rewound to step 16 successfully."),
    ("r", 1, "Rewound to step 1 successfully."),
    ("b", 16, "Rewound before response successfully."),
    ("b", 1, "Rewound before response successfully."),
    ("b", 13, "Rewound before response successfully."),
])
def test_rewind_keys_still_work_where_the_command_line_allows(base_dir, monkeypatch, key, step, status):
    app, _ = press(monkeypatch, base_dir, step, key)

    assert app.status_msg == status
    with open_db(base_dir / "conversations" / f"{CONV}.db") as conn:
        assert [row[0] for row in conn.execute("SELECT idx FROM steps ORDER BY idx")] == list(range(step))


def test_rewind_action_refuses_without_a_dialog_too(base_dir, monkeypatch):
    app, _, _ = open_tui(monkeypatch, base_dir, 2)
    before = snapshot(base_dir)

    assert app.execute_action_rewind(clear_task_logs=True) == (False, "Cannot rewind to a tool result; select the tool call at step 1.")
    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# --cleanup keeps every record of a later step on the same new number
# ---------------------------------------------------------------------------

KICKSTART = "__AGY_KICKSTART__"
FOLDERS = ".system_generated/steps"


def numbered_metadata(idx: int) -> bytes:
    return bytes_field(20, bytes_field(1, b"aaaaaaaa-1111-1111-1111-aaaaaaaaaaaa") + int_field(2, idx) + bytes_field(4, CONV.encode()))


def numbered_step(idx: int, shown: int | None = None) -> bytes:
    """A result naming its index in its metadata, in a wrapped copy of its metadata, and in its folder's path."""
    observation = (
        bytes_field(1, f"result of step {idx if shown is None else shown}".encode())
        + bytes_field(6, bytes_field(1, WRAPPED_TYPE) + bytes_field(2, bytes_field(5, numbered_metadata(idx))))
        + bytes_field(7, f"/brain/{CONV}/{FOLDERS}/{idx}/output.txt".encode())
    )
    return int_field(1, 132) + bytes_field(5, numbered_metadata(idx)) + bytes_field(140, bytes_field(2, observation))


def make_steps_real_shaped(base: Path) -> None:
    """Gives every step the stored index and the metadata column real sessions have."""
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("ALTER TABLE steps ADD COLUMN metadata BLOB")
        for (idx,) in conn.execute("SELECT idx FROM steps").fetchall():
            conn.execute("UPDATE steps SET step_payload = ?, metadata = ? WHERE idx = ?", (numbered_step(idx), numbered_metadata(idx), idx))


def add_kickstart(base: Path, step: int) -> None:
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("UPDATE steps SET step_type = 14, step_payload = ? WHERE idx = ?", (KICKSTART.encode(), step))
    for path in transcript_files(base):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] == step:
                record["content"] = KICKSTART
                record["type"] = "USER_INPUT"
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def add_step_folder(base: Path, step: int) -> None:
    folder = base / "brain" / CONV / ".system_generated" / "steps" / str(step)
    folder.mkdir(parents=True)
    (folder / "output.txt").write_text(f"output of step {step}", encoding="utf-8")


def step_folders(base: Path) -> dict[str, str]:
    root = base / "brain" / CONV / ".system_generated" / "steps"
    return {path.name: (path / "output.txt").read_text(encoding="utf-8") for path in root.iterdir()}


def transcript_indices(path: Path) -> list[int]:
    return [json.loads(line)["step_index"] for line in path.read_text(encoding="utf-8").splitlines()]


def test_cleanup_shifts_chunks_split_across_files(base_dir, monkeypatch):
    """A chunk without the removed step kept its old numbers, so it disagreed with the transcript."""
    add_kickstart(base_dir, 19)
    records = long_session_records(base_dir)
    write_transcript_as_chunks(base_dir, records)
    assert starts_inside_a_character(chunk_folder(base_dir)) != []

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert_chunks_match_transcript(base_dir)
    logs = base_dir / "brain" / CONV / ".system_generated" / "logs"
    assert transcript_indices(logs / "transcript_full.jsonl") == list(range(21))


def test_cleanup_shifts_a_transcript_that_lacks_the_kickstart(base_dir, monkeypatch):
    """The compact transcript can leave a step out, and it was only saved if it held the removed line."""
    add_kickstart(base_dir, 19)
    compact = base_dir / "brain" / CONV / ".system_generated" / "logs" / "transcript.jsonl"
    lines = [line for line in compact.read_text(encoding="utf-8").splitlines() if json.loads(line)["step_index"] != 19]
    compact.write_text("\n".join(lines) + "\n", encoding="utf-8")

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert transcript_indices(compact) == list(range(21))


def test_cleanup_renumbers_step_folders_so_outputs_stay_with_their_steps(base_dir, monkeypatch):
    """Folders kept their numbers, so a later step's output was attached to the wrong step."""
    add_kickstart(base_dir, 19)
    for step in (4, 19, 20, 21):
        add_step_folder(base_dir, step)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert step_folders(base_dir) == {"4": "output of step 4", "19": "output of step 20", "20": "output of step 21"}


@pytest.mark.parametrize("kickstarts, survivors", [
    ([19], [*range(19), 20, 21]),
    ([6], [*range(6), *range(7, 22)]),
    ([6, 19], [*range(6), *range(7, 19), 20, 21]),
    ([20, 21], list(range(20))),
])
def test_cleanup_updates_the_numbers_stored_inside_later_steps(base_dir, monkeypatch, kickstarts, survivors):
    """Every real step stores its own index, and its folder's path, which no longer matched its position."""
    make_steps_real_shaped(base_dir)
    for step in kickstarts:
        add_kickstart(base_dir, step)

    run_cli(monkeypatch, base_dir, "--cleanup")

    with open_db(base_dir / "conversations" / f"{CONV}.db") as conn:
        rows = conn.execute("SELECT idx, step_type, step_payload, metadata FROM steps ORDER BY idx").fetchall()
    assert [row[0] for row in rows] == list(range(len(survivors)))
    for new_index, (original, row) in enumerate(zip(survivors, rows)):
        if row[1] == 14:
            continue
        assert row[2] == numbered_step(new_index, shown=original)
        assert row[3] == numbered_metadata(new_index)


def test_cleanup_clears_the_stored_summary(base_dir, monkeypatch):
    """A summary written before the cleanup can still describe the kickstart."""
    add_kickstart(base_dir, 19)
    with open_db(base_dir / "conversation_summaries.db") as conn:
        conn.execute("UPDATE conversation_summaries SET raw_summary = ? WHERE conversation_id = ?", (b"mentions the kickstart", CONV))

    run_cli(monkeypatch, base_dir, "--cleanup")

    with open_db(base_dir / "conversation_summaries.db") as conn:
        assert conn.execute("SELECT raw_summary FROM conversation_summaries WHERE conversation_id = ?", (CONV,)).fetchone() == (None,)


def test_cleanup_dry_run_changes_nothing(base_dir, monkeypatch):
    make_steps_real_shaped(base_dir)
    add_kickstart(base_dir, 19)
    add_step_folder(base_dir, 20)
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup", "--dry-run")

    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# --fork is created beside the original, so --out-dir cannot apply to it
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step, extra", [("19", []), ("1", ["--replace-text", "NEW"]), ("1", ["--replace-text", "NEW", "--dry-run"])])
@pytest.mark.parametrize("out_flag", ["-o", "--out-dir"])
def test_fork_with_an_output_folder_is_refused(base_dir, tmp_path, monkeypatch, capsys, step, extra, out_flag):
    """The destination was ignored and the fork was added to the source folder, with a success message."""
    destination = tmp_path / "elsewhere"
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, step, *extra, "--fork", "b", out_flag, str(destination))

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box("--fork and --out-dir cannot be used together. A fork is always created beside the original.")
    assert snapshot(base_dir) == before
    assert not destination.exists()
# ---------------------------------------------------------------------------
# A subagent is only cut at a step that is known to be its own
# ---------------------------------------------------------------------------

def report_without_child_step(text: str = "Worker finished the analysis") -> bytes:
    return system_message_payload(MESSAGE_ID, CHILD, text)


def add_child_steps(base: Path, count: int) -> None:
    with open_db(base / "conversations" / f"{CHILD}.db") as conn:
        for idx in range(6, count):
            conn.execute("INSERT INTO steps VALUES (?, 15, 3, ?)", (idx, b"child step"))


@pytest.mark.parametrize("exit_mode", ["crash", "complete", "keep-alive"])
def test_report_with_no_known_child_step_is_refused(base_dir, monkeypatch, capsys, exit_mode):
    """The parent's step number was used instead, which is meaningless to the child: 40 steps became 16."""
    set_step_payload(base_dir, CONV, REPORT_STEP, report_without_child_step())
    add_child_steps(base_dir, 40)
    before = snapshot(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", exit_mode, "--replace-text", "NEW REPORT")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(
        f"Could not tell which step of subagent {CHILD} sent the report at step {REPORT_STEP}. Use --child-step to name it."
    )
    assert snapshot(base_dir) == before


def test_child_step_option_names_the_cut(base_dir, monkeypatch):
    set_step_payload(base_dir, CONV, REPORT_STEP, report_without_child_step())
    add_child_steps(base_dir, 40)

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "crash", "--child-step", "30")

    assert sorted(child_steps(base_dir)) == list(range(31))


def test_report_can_change_when_the_child_has_no_database(base_dir, monkeypatch):
    """With no child to cut, there is no wrong place to cut it."""
    set_step_payload(base_dir, CONV, REPORT_STEP, report_without_child_step())
    (base_dir / "conversations" / f"{CHILD}.db").unlink()

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "keep-alive", "--replace-text", "NEW REPORT")

    assert notification_text(base_dir, REPORT_STEP) == "NEW REPORT"


def test_child_step_from_the_message_file_is_still_used(base_dir, monkeypatch):
    set_step_payload(base_dir, CONV, REPORT_STEP, report_without_child_step())
    add_child_steps(base_dir, 40)
    path = write_message_file(base_dir, MESSAGE_ID, CHILD)
    path.write_text(json.dumps({"id": MESSAGE_ID, "sender": CHILD, "recipient": CONV, "content": "text",
                                "sourceMetadata": {"tool": {"stepIndex": 25}}}), encoding="utf-8")

    run_cli(monkeypatch, base_dir, str(REPORT_STEP), "--subagent-exit", "crash")

    assert sorted(child_steps(base_dir)) == list(range(26))
# ---------------------------------------------------------------------------
# Changing a subagent report keeps the kept step's own folder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("exit_mode, kept, removed", [
    ("keep-alive", ["14", "15"], ["16", "17"]),
    ("crash", ["14", "15"], ["16", "17"]),
])
def test_report_change_keeps_the_folder_of_the_step_it_keeps(base_dir, monkeypatch, exit_mode, kept, removed):
    """The cut treated the kept step as discarded and deleted its folder."""
    for step in map(int, kept + removed):
        add_step_folder(base_dir, step)

    run_cli(monkeypatch, base_dir, "15", "--subagent-exit", exit_mode, "--replace-text", "NEW REPORT")

    assert step_folders(base_dir) == {name: f"output of step {name}" for name in kept}


# ---------------------------------------------------------------------------
# A fork never reaches the original subagent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    ["--subagent-exit", "crash"],
    ["--subagent-exit", "complete"],
    ["--subagent-exit", "keep-alive", "--replace-text", "NEW REPORT"],
])
def test_fork_at_a_report_stops_when_the_subagent_cannot_be_copied(base_dir, monkeypatch, capsys, options):
    """With nothing to copy, the change went to the original: its catalog row was killed and its transcript cut."""
    (base_dir / "conversations" / f"{CHILD}.db").unlink()
    before = originals(base_dir)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, base_dir, "15", *options, "--fork", "b")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == error_box(
        f"Cannot fork at this report: the database of subagent {CHILD} is missing, so the fork could not have its own copy."
    )
    assert_no_fork_exists_except_missing_child(base_dir)
    assert originals(base_dir) == before


def assert_no_fork_exists_except_missing_child(base: Path) -> None:
    assert [path.stem for path in (base / "conversations").iterdir()] == [CONV]
    assert sorted(path.name for path in (base / "brain").iterdir()) == [CONV, CHILD]
    assert lineage(base) == []


def test_fork_still_drops_a_subagent_it_does_not_need_and_cannot_copy(base_dir, monkeypatch):
    """Only the subagent being changed is required: others with no database are simply left out of the fork."""
    (base_dir / "conversations" / f"{CHILD}.db").unlink()

    run_cli(monkeypatch, base_dir, "1", "--replace-text", "NEW TEXT", "--fork", "b")

    assert len(lineage(base_dir)) == 1


# ---------------------------------------------------------------------------
# The record of which messages were read survives a rewind
# ---------------------------------------------------------------------------

ROUTES_THAT_CUT = [
    pytest.param(["19"], id="rewind"),
    pytest.param(["16"], id="rewind-before-reply"),
    pytest.param(["1", "--replace-text", "NEW"], id="tool"),
    pytest.param(["11", "--replace-text", "NEW"], id="manage-task"),
    pytest.param(["17", "--replace-text", "NEW"], id="task-notification"),
    pytest.param(["15", "--subagent-exit", "keep-alive", "--replace-text", "NEW"], id="report"),
]
OLD_MESSAGE = "99999999-0000-0000-0000-000000000001"
NEW_MESSAGE = "99999999-0000-0000-0000-000000000002"


def add_read_record(base: Path) -> Path:
    """An old message, a message from after the cut, and the record that both were read, which is always recent."""
    old = write_message_file(base, OLD_MESSAGE, "system")
    write_message_file(base, NEW_MESSAGE, "system")
    os.utime(old, (1000, 1000))
    record = old.parent / "read.json"
    record.write_text(json.dumps({OLD_MESSAGE: True, NEW_MESSAGE: True}), encoding="utf-8")
    return record


@pytest.mark.parametrize("args", ROUTES_THAT_CUT)
def test_rewind_keeps_the_record_of_read_messages(base_dir, monkeypatch, args):
    """It was deleted as a recent file, so old messages would look unread on resume."""
    record = add_read_record(base_dir)

    run_cli(monkeypatch, base_dir, *args)

    assert json.loads(record.read_text(encoding="utf-8")) == {OLD_MESSAGE: True}
    assert (record.parent / f"{OLD_MESSAGE}.json").exists()
    assert not (record.parent / f"{NEW_MESSAGE}.json").exists()


@pytest.mark.parametrize("damage", ["", "not json", "[]", "\x00"])
def test_damaged_read_record_is_left_alone(base_dir, monkeypatch, damage):
    record = add_read_record(base_dir)
    record.write_text(damage, encoding="utf-8")

    run_cli(monkeypatch, base_dir, "19")

    assert record.read_text(encoding="utf-8") == damage


# ---------------------------------------------------------------------------
# A task message's file survives when it had to be written anew
# ---------------------------------------------------------------------------

def test_message_file_written_for_an_edited_notification_is_kept(base_dir, monkeypatch):
    """A file written moments earlier looked recent to the cleanup that follows, so it was deleted at once."""
    messages = base_dir / "brain" / CONV / ".system_generated" / "messages"
    messages.mkdir()

    run_cli(monkeypatch, base_dir, "17", "--replace-text", "NEW MESSAGE")

    [written] = list(messages.glob("*.json"))
    assert json.loads(written.read_text(encoding="utf-8"))["content"] == "NEW MESSAGE"


# ---------------------------------------------------------------------------
# Subagents spawned after the cut have not happened yet
# ---------------------------------------------------------------------------

def write_descriptor(base: Path, child: str, content: str) -> Path:
    folder = base / "brain" / CONV / ".system_generated" / "subagents"
    folder.mkdir(exist_ok=True)
    path = folder / f"{child}.json"
    path.write_text(content, encoding="utf-8")
    return path


def descriptor(spawn_step) -> str:
    return json.dumps({"conversationId": CHILD, "spawnStepIndex": spawn_step, "state": "SUBAGENT_STATE_RUNNING",
                       "subagentDescriptor": {}, "workspaceUris": []})


@pytest.mark.parametrize("args", [
    pytest.param(["0"], id="rewind"),
    pytest.param(["1", "--replace-text", "NEW"], id="tool"),
    pytest.param(["11", "--replace-text", "NEW"], id="manage-task"),
])
def test_cut_before_the_spawn_removes_the_subagents_record(base_dir, monkeypatch, capsys, args):
    """The record stayed, so the rewound parent still listed a subagent it had not started."""
    path = write_descriptor(base_dir, CHILD, descriptor(14))

    run_cli(monkeypatch, base_dir, *args)

    assert not path.exists()
    assert "  - Removed 1 record(s) of subagents spawned after this point." in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("args, spawn", [
    pytest.param(["19"], 14, id="rewind-later"),
    pytest.param(["16"], 14, id="rewind-to-next-step"),
    pytest.param(["13", "--before-response"], 12, id="spawned-at-the-last-kept-step"),
    pytest.param(["17", "--replace-text", "NEW"], 14, id="notification"),
    pytest.param(["15", "--subagent-exit", "keep-alive", "--replace-text", "NEW"], 14, id="the-report-itself"),
])
def test_cut_after_the_spawn_keeps_the_subagents_record(base_dir, monkeypatch, args, spawn):
    path = write_descriptor(base_dir, CHILD, descriptor(spawn))
    expected = descriptor(spawn)

    run_cli(monkeypatch, base_dir, *args)

    assert path.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize("content", [
    json.dumps({"conversationId": CHILD}),
    json.dumps({"spawnStepIndex": None}),
    json.dumps({"spawnStepIndex": "14"}),
    json.dumps({"spawnStepIndex": True}),
    "[]",
    "not json",
    "",
    "\x00",
])
def test_record_without_a_usable_spawn_step_is_left_alone(base_dir, monkeypatch, content):
    """Without a step to compare, removing the record would be a guess."""
    path = write_descriptor(base_dir, CHILD, content)

    run_cli(monkeypatch, base_dir, "0")

    assert path.read_text(encoding="utf-8") == content


def test_dry_run_reports_the_records_it_would_remove(base_dir, monkeypatch, capsys):
    write_descriptor(base_dir, CHILD, descriptor(14))
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "0", "--dry-run")

    assert "[DRY-RUN] Would remove 1 record(s) of subagents spawned after this point." in capsys.readouterr().out.splitlines()
    assert snapshot(base_dir) == before


def test_fork_before_the_spawn_keeps_the_originals_record(base_dir, monkeypatch):
    path = write_descriptor(base_dir, CHILD, descriptor(14))
    expected = descriptor(14)

    run_cli(monkeypatch, base_dir, "1", "--replace-text", "NEW", "--fork", "b")

    fork_id = lineage(base_dir)[0][0]
    assert path.read_text(encoding="utf-8") == expected
    assert not (base_dir / "brain" / fork_id / ".system_generated" / "subagents" / f"{CHILD}.json").exists()


# ---------------------------------------------------------------------------
# --replace-web-content leaves the rest of the record intact
# ---------------------------------------------------------------------------

PAGE_FOLDER = "brain/" + CONV + "/.system_generated/steps/8"
SAVED_NOTE = f"Content saved to /{PAGE_FOLDER}/content.md\n\n"


def save_page(base: Path, text: str) -> Path:
    folder = base / PAGE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "content.md").write_bytes(text.encode("utf-8"))
    return folder / "content.md"


@pytest.mark.parametrize("old_page, new_page", [
    ("Example Domain\nThis domain is for examples.", "NEW PAGE"),
    ("line one\r\nline two\r\n", "새 페이지\r\n두 번째 줄"),
    ("Example Domain", "Example Domain, changed"),
])
def test_web_content_changes_the_page_inside_the_stored_result(base_dir, monkeypatch, old_page, new_page):
    """Only content.md changed, while the agent reads the stored result, which holds the page as well."""
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + old_page), TIMESTAMPS + "Page saved.")
    page_file = save_page(base_dir, old_page)

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", new_page)

    assert stored_payload(base_dir, 8) == shape_plain(SAVED_NOTE + new_page)
    assert page_file.read_bytes() == new_page.encode("utf-8")
    assert shown_texts(base_dir, 8) == [TIMESTAMPS + "Page saved."] * 4


def test_web_content_also_changes_a_transcript_that_shows_the_page(base_dir, monkeypatch):
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + SAVED_NOTE + "OLD PAGE")
    save_page(base_dir, "OLD PAGE")

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE")

    assert shown_texts(base_dir, 8) == [TIMESTAMPS + SAVED_NOTE + "NEW PAGE"] * 4


WEB_NOTE = "  - Note: the saved page is not in the stored result, so the result was left as it is. Use --replace-text to change it."


@pytest.mark.parametrize("saved", [None, "a page that the stored result does not hold", ""])
def test_web_content_leaves_a_result_that_does_not_hold_the_saved_page(base_dir, monkeypatch, capsys, saved):
    """A result can hold only a pointer to content.md, which overwriting it would break, so it stays and a note says so."""
    store_result(base_dir, 8, shape_plain("Saved to content.md"), TIMESTAMPS + "Saved to content.md")
    if saved is not None:
        save_page(base_dir, saved)

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE")

    assert stored_payload(base_dir, 8) == shape_plain("Saved to content.md")
    assert shown_texts(base_dir, 8) == [TIMESTAMPS + "Saved to content.md"] * 4
    assert (base_dir / PAGE_FOLDER / "content.md").read_text(encoding="utf-8") == "NEW PAGE"
    assert WEB_NOTE in capsys.readouterr().out.splitlines()


def test_web_content_note_is_absent_when_the_page_was_found(base_dir, monkeypatch, capsys):
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + "Page saved.")
    save_page(base_dir, "OLD PAGE")

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE")

    assert WEB_NOTE not in capsys.readouterr().out.splitlines()


def test_web_content_from_a_file_is_used_the_same_way(base_dir, tmp_path, monkeypatch):
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + "Page saved.")
    save_page(base_dir, "OLD PAGE")
    new_page = tmp_path / "page.md"
    new_page.write_text("PAGE FROM A FILE", encoding="utf-8")

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", str(new_page))

    assert stored_payload(base_dir, 8) == shape_plain(SAVED_NOTE + "PAGE FROM A FILE")


def test_web_content_with_a_result_replacement_keeps_each_where_it_was_asked(base_dir, monkeypatch):
    """--replace-text names the stored result, so the page given with it only goes to content.md."""
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + "Page saved.")
    page_file = save_page(base_dir, "OLD PAGE")

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE", "--replace-text", "NEW RESULT")

    assert stored_payload(base_dir, 8) == shape_plain("NEW RESULT")
    assert page_file.read_text(encoding="utf-8") == "NEW PAGE"


def test_web_content_fork_leaves_the_original_page_alone(base_dir, monkeypatch):
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + "Page saved.")
    save_page(base_dir, "OLD PAGE")
    before = originals(base_dir)

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE", "--fork", "b")

    fork_id = lineage(base_dir)[0][0]
    fork_note = SAVED_NOTE.replace(CONV, fork_id)
    assert stored_payload(base_dir, 8, fork_id) == shape_plain(fork_note + "NEW PAGE").replace(CONV.encode(), fork_id.encode())
    assert originals(base_dir, fork_id) == before


def test_web_content_dry_run_changes_nothing(base_dir, monkeypatch):
    store_result(base_dir, 8, shape_plain(SAVED_NOTE + "OLD PAGE"), TIMESTAMPS + "Page saved.")
    save_page(base_dir, "OLD PAGE")
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "7", "--replace-web-content", "NEW PAGE", "--dry-run")

    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# --show-step on a tool call that has no result yet
# ---------------------------------------------------------------------------

def test_show_step_on_a_last_step_tool_call(base_dir, monkeypatch, capsys):
    """Looking up the result of the last step raised an error that ended in a traceback."""
    with open_db(base_dir / "conversations" / f"{CONV}.db") as conn:
        conn.execute("DELETE FROM steps WHERE idx > 1")

    run_cli(monkeypatch, base_dir, "--show-step", "1")

    lines = capsys.readouterr().out.splitlines()
    assert "Category:     tool_call_read" in lines
    assert [line for line in lines if line.startswith("Paired Res:")] == []
# ---------------------------------------------------------------------------
# A plain rewind does not leave a session marked as running
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first", [["16"], ["1", "--replace-text", "NEW"]], ids=["armed-by-rewind", "armed-by-intervention"])
def test_plain_rewind_clears_the_running_status(base_dir, monkeypatch, first):
    """The status stayed as an earlier command set it, and a fork of the session inherited it."""
    run_cli(monkeypatch, base_dir, *first)
    assert run_state(base_dir, CONV) == ("CASCADE_RUN_STATUS_RUNNING", 1)

    run_cli(monkeypatch, base_dir, "0")

    assert run_state(base_dir, CONV) == ("CASCADE_RUN_STATUS_IDLE", 0)


def test_rewind_before_a_response_still_marks_the_session_running(base_dir, monkeypatch):
    run_cli(monkeypatch, base_dir, "16")
    assert run_state(base_dir, CONV) == ("CASCADE_RUN_STATUS_RUNNING", 1)


# ---------------------------------------------------------------------------
# The proxy removes a kickstart only when the whole request is the token
# ---------------------------------------------------------------------------

def wrapped_request(text: str) -> str:
    """How a typed prompt reaches the model in a real request: wrapped in tags, with the local time added."""
    return (f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n"
            "The current local time is: 2026-11-08T01:05:31+09:00.\n</ADDITIONAL_METADATA>")


@pytest.mark.parametrize("kickstart", [
    pytest.param(wrapped_request(TOKEN), id="real-wrapped"),
    pytest.param(f"<USER_REQUEST>\n{TOKEN}\n</USER_REQUEST>", id="wrapped-without-time"),
    pytest.param(f"<USER_REQUEST>{TOKEN}</USER_REQUEST>", id="wrapped-without-newlines"),
    pytest.param(f"  \n{TOKEN}\n  ", id="bare-with-whitespace"),
    pytest.param(TOKEN, id="bare"),
])
def test_proxy_removes_a_kickstart_in_the_real_request_format(monkeypatch, tmp_path, kickstart):
    """The real request wraps the prompt, so only the text inside the tags may be compared with the token."""
    turns = [text_turn("user", "Real task"), text_turn("model", "Calling a tool"), text_turn("user", kickstart),
             text_turn("user", NOTICE), text_turn("model", "Answer")]
    assert after_proxy(monkeypatch, tmp_path, turns) == [turns[0], turns[1], turns[4]]


@pytest.mark.parametrize("prompt", [
    pytest.param(wrapped_request(f"What does {TOKEN} mean?"), id="wrapped-question"),
    pytest.param(wrapped_request(f"{TOKEN} and then continue"), id="wrapped-token-plus-words"),
    pytest.param(wrapped_request(f"{TOKEN}\n{TOKEN}"), id="wrapped-token-twice"),
    pytest.param(wrapped_request(TOKEN.lower()), id="wrapped-other-case"),
    pytest.param(f"Why did the agent say {TOKEN} in the logs?", id="bare-question"),
    pytest.param(f"<USER_REQUEST>\nhello\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n{TOKEN}\n</ADDITIONAL_METADATA>", id="token-only-in-metadata"),
    pytest.param(f"<USER_REQUEST>\n{TOKEN}\n", id="unclosed-tag"),
])
def test_proxy_keeps_a_real_prompt_that_contains_the_token(monkeypatch, tmp_path, prompt):
    """Any prompt containing the token used to be deleted, together with the notice after it."""
    turns = [text_turn("user", "Real task"), text_turn("user", prompt), text_turn("user", NOTICE), text_turn("model", "Answer")]
    assert after_proxy(monkeypatch, tmp_path, turns) == turns


@given(st.text(min_size=1, max_size=40).filter(lambda text: text.strip() != TOKEN))
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_proxy_keeps_any_wrapped_prompt_that_is_not_the_token(monkeypatch, tmp_path, text):
    """For any typed text other than the token, the request reaches the model unchanged."""
    turns = [text_turn("user", wrapped_request(text)), text_turn("model", "Answer")]
    assert after_proxy(monkeypatch, tmp_path, turns) == turns


# ---------------------------------------------------------------------------
# --cleanup also removes the notice that the kickstart's turn added
# ---------------------------------------------------------------------------

NOTICE_ID = "cccccccc-cccc-cccc-cccc-cccccccccccc"
RESTART_NOTICE = ("The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n<SYSTEM_MESSAGE>\n"
                  "[Message] timestamp=2026-11-07T16:03:52Z sender=system priority=MESSAGE_PRIORITY_LOW "
                  "content=[Notice] All your subagents and background tasks have been stopped due to server restart.\n</SYSTEM_MESSAGE>")


def session_records(base: Path) -> list[dict]:
    path = base / "brain" / CONV / ".system_generated" / "logs" / "transcript_full.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def step_types(base: Path) -> list[int]:
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        return [row[0] for row in conn.execute("SELECT step_type FROM steps ORDER BY idx")]


def expected_after_removing(records: list[dict], types: list[int], removed: set[int]) -> tuple[list[str], list[int]]:
    """A plain oracle: the contents and step types left once the removed steps are gone."""
    return ([r.get("content") for r in records if r["step_index"] not in removed],
            [t for i, t in enumerate(types) if i not in removed])


def set_system_notice(base: Path, step: int, payload: bytes, shown: str = RESTART_NOTICE) -> None:
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("UPDATE steps SET step_type = 101, step_payload = ? WHERE idx = ?", (payload, step))
    for path in transcript_files(base):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] == step:
                record.update(type="SYSTEM_MESSAGE", source="SYSTEM", content=shown)
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


@pytest.mark.parametrize("notice_payload, file_removed", [
    pytest.param(system_message_payload(NOTICE_ID, "system", "[Notice] All your subagents have been stopped"), True, id="sender-in-database"),
    # With no message ID stored, nothing ties the step to a message file, so the file is not guessed at
    pytest.param(int_field(1, 101) + int_field(4, 3) + bytes_field(5, bytes_field(12, b"meta")), False, id="sender-only-in-transcript"),
])
def test_cleanup_removes_the_notice_that_followed_the_kickstart(base_dir, monkeypatch, notice_payload, file_removed):
    """The notice stayed, so the next request still told the model that its tasks had been stopped."""
    add_kickstart(base_dir, 17)
    set_system_notice(base_dir, 18, notice_payload)
    messages = write_message_file(base_dir, NOTICE_ID, "system").parent
    (messages / "read.json").write_text(json.dumps({NOTICE_ID: True, "other": True}), encoding="utf-8")
    contents, types = expected_after_removing(session_records(base_dir), step_types(base_dir), {17, 18})

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert [r.get("content") for r in session_records(base_dir)] == contents
    assert [r["step_index"] for r in session_records(base_dir)] == list(range(len(contents)))
    assert step_types(base_dir) == types
    assert (messages / f"{NOTICE_ID}.json").exists() == (not file_removed)
    expected_record = {} if file_removed else {NOTICE_ID: True, "other": True}
    assert json.loads((messages / "read.json").read_text(encoding="utf-8")) == expected_record


def test_cleanup_removes_consecutive_notices(base_dir, monkeypatch):
    add_kickstart(base_dir, 17)
    set_system_notice(base_dir, 18, system_message_payload(NOTICE_ID, "system", "first notice"))
    set_system_notice(base_dir, 19, system_message_payload("dddddddd-0000-0000-0000-000000000000", "system", "second notice"))
    contents, types = expected_after_removing(session_records(base_dir), step_types(base_dir), {17, 18, 19})

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert [r.get("content") for r in session_records(base_dir)] == contents
    assert step_types(base_dir) == types


@pytest.mark.parametrize("kickstart, removed", [
    pytest.param(20, {20}, id="task-message-after-the-kickstart"),
    pytest.param(16, {16}, id="notice-not-straight-after"),
    pytest.param(21, {21}, id="kickstart-is-the-last-step"),
])
def test_cleanup_keeps_messages_that_are_not_the_kickstarts_notice(base_dir, monkeypatch, kickstart, removed):
    """A task finishing is real information, and a notice further on belongs to a later turn."""
    add_kickstart(base_dir, kickstart)
    contents, types = expected_after_removing(session_records(base_dir), step_types(base_dir), removed)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert [r.get("content") for r in session_records(base_dir)] == contents
    assert step_types(base_dir) == types


def test_cleanup_dry_run_names_the_notice_and_changes_nothing(base_dir, monkeypatch, capsys):
    add_kickstart(base_dir, 17)
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup", "--dry-run")

    assert "[DRY-RUN] Would also delete Step 18, the system notice added with the kickstart." in capsys.readouterr().out.splitlines()
    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# The display copy in steps.render_info changes with the result
# ---------------------------------------------------------------------------

def render_copy(code: int, output: str) -> bytes:
    """The copy real sessions keep in steps.render_info: the same record as field 140.2.3 of the result."""
    record = bytes_field(1, b"cat original 1") + bytes_field(2, b"/tmp/original") + int_field(3, code) + bytes_field(4, output.encode())
    return LABELS + bytes_field(10, bytes_field(3, record))


def task_render_copy(text: str) -> bytes:
    return LABELS + bytes_field(10, bytes_field(1, text.encode()))


def set_render_info(base: Path, step: int, value, conv_id: str = CONV) -> None:
    with open_db(base / "conversations" / f"{conv_id}.db") as conn:
        if "render_info" not in [row[1] for row in conn.execute("PRAGMA table_info(steps)")]:
            conn.execute("ALTER TABLE steps ADD COLUMN render_info BLOB")
        conn.execute("UPDATE steps SET render_info = ? WHERE idx = ?", (value, step))


def render_info(base: Path, step: int, conv_id: str = CONV):
    with open_db(base / "conversations" / f"{conv_id}.db") as conn:
        return conn.execute("SELECT render_info FROM steps WHERE idx = ?", (step,)).fetchone()[0]


ORIGINAL_OUTPUT = "value 1 and the original output"


@pytest.mark.parametrize("options, expected", [
    pytest.param(["--replace-text", "NEW OUTPUT"], render_copy(0, "NEW OUTPUT"), id="whole"),
    pytest.param(["--replace-old", "original", "--replace-new", "CHANGED"], render_copy(0, ORIGINAL_OUTPUT.replace("original", "CHANGED")), id="partial"),
    pytest.param(["--replace-old", "1", "--replace-new", "9"], render_copy(0, ORIGINAL_OUTPUT.replace("1", "9")), id="partial-short-text"),
    pytest.param(["--simulate-error", "3", "--error-output", "disk full"], render_copy(3, "disk full"), id="simulated-error"),
])
def test_display_copy_of_a_command_changes_with_the_result(base_dir, monkeypatch, options, expected):
    """It kept the original output, so Antigravity's display could show what the agent was no longer told."""
    store_result(base_dir, 4, shape_newest_command(ORIGINAL_OUTPUT), TIMESTAMPS + ORIGINAL_OUTPUT)
    set_render_info(base_dir, 4, render_copy(0, ORIGINAL_OUTPUT))

    run_cli(monkeypatch, base_dir, "3", *options)

    assert render_info(base_dir, 4) == expected


def test_display_copy_of_a_task_result_changes_with_it(base_dir, monkeypatch):
    store_result(base_dir, 12, result_step(bytes_field(1, b"task running") + bytes_field(3, task_render_copy("task running"))), TIMESTAMPS + "task running")
    set_render_info(base_dir, 12, task_render_copy("task running"))

    run_cli(monkeypatch, base_dir, "11", "--replace-text", "task finished")

    assert render_info(base_dir, 12) == task_render_copy("task finished")


@pytest.mark.parametrize("value", [
    pytest.param(None, id="empty"),
    pytest.param(b"", id="empty-bytes"),
    pytest.param(b"\xff\x00broken", id="unreadable"),
    pytest.param(b"\x00", id="null-byte"),
    pytest.param(LABELS, id="no-record"),
    pytest.param(bytes_field(10, bytes_field(3, bytes_field(1, b"cat original 1"))), id="record-without-output"),
])
def test_display_copy_that_holds_no_output_is_left_alone(base_dir, monkeypatch, value):
    store_result(base_dir, 4, shape_newest_command(ORIGINAL_OUTPUT), TIMESTAMPS + ORIGINAL_OUTPUT)
    set_render_info(base_dir, 4, value)

    run_cli(monkeypatch, base_dir, "3", "--replace-old", "original", "--replace-new", "CHANGED")

    assert render_info(base_dir, 4) == value


def test_display_copy_changes_in_a_fork_and_not_in_the_original(base_dir, monkeypatch):
    store_result(base_dir, 4, shape_newest_command(ORIGINAL_OUTPUT), TIMESTAMPS + ORIGINAL_OUTPUT)
    set_render_info(base_dir, 4, render_copy(0, ORIGINAL_OUTPUT))

    run_cli(monkeypatch, base_dir, "3", "--replace-text", "NEW OUTPUT", "--fork", "b")

    assert render_info(base_dir, 4, lineage(base_dir)[0][0]) == render_copy(0, "NEW OUTPUT")
    assert render_info(base_dir, 4) == render_copy(0, ORIGINAL_OUTPUT)


def test_display_copy_is_not_changed_by_a_dry_run(base_dir, monkeypatch):
    store_result(base_dir, 4, shape_newest_command(ORIGINAL_OUTPUT), TIMESTAMPS + ORIGINAL_OUTPUT)
    set_render_info(base_dir, 4, render_copy(0, ORIGINAL_OUTPUT))
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "3", "--replace-text", "NEW OUTPUT", "--dry-run")

    assert snapshot(base_dir) == before


# ---------------------------------------------------------------------------
# --cleanup finds kickstarts by the same whole-prompt rule as the proxy
# ---------------------------------------------------------------------------

def set_prompt(base: Path, step: int, typed: str, stored: bytes | None = None) -> None:
    """A prompt as real sessions keep it: the wrapped request in the transcript, and the text in the database."""
    with open_db(base / "conversations" / f"{CONV}.db") as conn:
        conn.execute("UPDATE steps SET step_type = 14, step_payload = ? WHERE idx = ?",
                     (stored if stored is not None else bytes_field(1, typed.encode()), step))
    for path in transcript_files(base):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["step_index"] == step:
                record.update(type="USER_INPUT", source="USER_EXPLICIT", content=wrapped_request(typed))
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def write_history(base: Path, entries: list[dict]) -> None:
    (base / "history.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")


def read_history(base: Path) -> list[dict]:
    return [json.loads(line) for line in (base / "history.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("typed", [
    f"What does {TOKEN} mean?",
    f"{TOKEN} and then continue",
    f"{TOKEN}\n{TOKEN}",
    TOKEN.lower(),
])
def test_cleanup_keeps_a_real_prompt_that_contains_the_token(base_dir, monkeypatch, capsys, typed):
    """Any prompt containing the token was deleted as a kickstart, while the proxy now sends it to the model."""
    set_prompt(base_dir, 19, typed)
    before = snapshot(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert capsys.readouterr().out == f"No kickstart step containing token '{TOKEN}' was found in conversation {CONV}.\n"
    assert snapshot(base_dir) == before


def test_cleanup_removes_a_kickstart_in_the_real_prompt_format(base_dir, monkeypatch):
    set_prompt(base_dir, 17, TOKEN)
    set_prompt(base_dir, 19, f"What does {TOKEN} mean?")
    contents, types = expected_after_removing(session_records(base_dir), step_types(base_dir), {17, 18})

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert [r.get("content") for r in session_records(base_dir)] == contents
    assert step_types(base_dir) == types


@pytest.mark.parametrize("stored, removed", [
    pytest.param(TOKEN.encode(), True, id="token-alone"),
    pytest.param(bytes_field(1, f"  {TOKEN}\n".encode()), True, id="token-in-a-field"),
    pytest.param(bytes_field(1, f"Why {TOKEN}?".encode()), False, id="quoted-in-a-field"),
    pytest.param(b"\xff\x00" + TOKEN.encode(), False, id="unreadable-with-token"),
])
def test_cleanup_without_a_transcript_record_reads_the_stored_prompt(base_dir, monkeypatch, stored, removed):
    """Without a transcript line, the stored prompt decides, by the same rule."""
    set_prompt(base_dir, 19, "placeholder", stored)
    for path in transcript_files(base_dir):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if json.loads(line)["step_index"] != 19]
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    before_types = step_types(base_dir)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert step_types(base_dir) == ([t for i, t in enumerate(before_types) if i != 19] if removed else before_types)


def test_cleanup_removes_only_this_sessions_kickstart_from_history(base_dir, monkeypatch):
    """Every history line containing the token was dropped, including real prompts and other sessions."""
    set_prompt(base_dir, 17, TOKEN)
    entries = [
        {"conversationId": CONV, "display": "first prompt", "timestamp": 1},
        {"conversationId": CONV, "display": TOKEN, "timestamp": 2},
        {"conversationId": CONV, "display": f"What does {TOKEN} mean?", "timestamp": 3},
        {"conversationId": CHILD, "display": TOKEN, "timestamp": 4},
        {"display": "global command", "timestamp": 5},
    ]
    write_history(base_dir, entries)

    run_cli(monkeypatch, base_dir, "--cleanup")

    assert read_history(base_dir) == [entries[0], entries[2], entries[3], entries[4]]
