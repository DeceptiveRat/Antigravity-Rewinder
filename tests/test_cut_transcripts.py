"""
agy appends to its transcripts as it goes, so a write that stops part way can leave the last line cut inside a
character. Transcripts were read as strict UTF-8, so such a session could not be rewound, changed, forked, cleaned up,
listed or searched: 10 of 11 commands stopped, two with a traceback. Damaged bytes are now carried through unchanged,
as the chunk folders already were.
"""

import json

import pytest

from test_forks import CONV, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)
from test_review_bugs import add_kickstart

# A line being written when agy stopped: the last character is cut after its first byte
CUT_LINE = '{"step_index": 22, "content": "한'.encode("utf-8")[:-1]
COMMANDS = [["16"], ["19"], ["16", "--dry-run"], ["1", "--replace-text", "NEW"], ["15", "--subagent-exit", "crash"],
            ["17", "--task-status", "failed"], ["16", "--fork", "b"], ["--cleanup"], ["--list"], ["--show-step", "3"],
            ["second prompt"]]


def transcripts(base) -> list:
    logs = base / "brain" / CONV / ".system_generated" / "logs"
    return [logs / "transcript_full.jsonl", logs / "transcript.jsonl"]


def cut_transcripts(base) -> None:
    for path in transcripts(base):
        path.write_bytes(path.read_bytes() + CUT_LINE)


@pytest.mark.parametrize("command", COMMANDS, ids=[" ".join(c) for c in COMMANDS])
def test_a_transcript_cut_inside_a_character_does_not_stop_a_command(base_dir, monkeypatch, capsys, command):
    add_kickstart(base_dir, 19)
    cut_transcripts(base_dir)

    run_cli(monkeypatch, base_dir, *command)

    err = capsys.readouterr().err
    assert ("Error" in err, "Traceback" in err) == (False, False)
    # The damaged bytes survive. A command that rewrites the transcript ends the cut line, as it ends every line it
    # keeps, so the next line agy writes starts on its own line.
    for path in transcripts(base_dir):
        data = path.read_bytes()
        assert data.count(CUT_LINE) == 1
        assert data.endswith(CUT_LINE) or (CUT_LINE + b"\n") in data


@pytest.mark.parametrize("command, kept", [(["16"], 16), (["--cleanup"], 21)])
def test_the_readable_lines_are_still_changed_as_usual(base_dir, monkeypatch, command, kept):
    add_kickstart(base_dir, 19)
    cut_transcripts(base_dir)

    run_cli(monkeypatch, base_dir, *command)

    for path in transcripts(base_dir):
        data = path.read_bytes()
        assert data.endswith(CUT_LINE + b"\n")
        lines = data[:-len(CUT_LINE) - 1].decode("utf-8").splitlines()
        assert [json.loads(line)["step_index"] for line in lines] == list(range(kept))


def test_history_with_a_damaged_line_keeps_it_unchanged(base_dir, monkeypatch):
    history = base_dir / "history.jsonl"
    history.write_bytes(history.read_bytes() + CUT_LINE + b"\n")

    run_cli(monkeypatch, base_dir, "16")

    assert history.read_bytes().endswith(CUT_LINE + b"\n")
