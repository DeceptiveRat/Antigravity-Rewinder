"""
When the transcript does not hold an ask_question call's arguments, the questions are read from the stored steps,
where they are JSON. Only the result step was searched, which holds them only when it repeats the call's arguments,
and the end of the JSON was found by counting braces, including those inside strings. So a question or an option
holding a brace, or a result without the arguments, made --choice stop with "Could not extract 'questions'".
"""

import json

import pytest

from test_forks import CONV, base_dir, bytes_field, run_cli, step_payload, tool_result_payload  # noqa: F401
from test_review_bugs import set_step_payload

CALL = 9


def arguments(questions: list) -> bytes:
    return bytes_field(1, bytes_field(2, json.dumps({"questions": questions}).encode("utf-8")))


def result(text: str, questions: list | None = None) -> bytes:
    """A result, which in real sessions repeats the call's arguments in field 140.1."""
    copy = arguments(questions) if questions is not None else b""
    return bytes_field(140, copy + bytes_field(2, bytes_field(1, text.encode("utf-8"))))


QUESTIONS = [
    pytest.param("Use {x} or }y{?", ["A {1}", "B"], "2", "B", id="braces-in-the-question"),
    pytest.param("Which?", ["closing }", "opening {"], "1", "closing }", id="braces-in-a-label"),
    pytest.param('Quote " and \\ too {', ["a\"b", "c"], "1", 'a"b', id="escapes-and-a-brace"),
    pytest.param("Plain question", ["yes", "no"], "2", "no", id="no-braces"),
]


@pytest.mark.parametrize("where", ["in-the-call", "in-the-result"])
@pytest.mark.parametrize("question, labels, choice, answer", QUESTIONS)
def test_questions_are_read_whole_from_the_stored_steps(base_dir, monkeypatch, where, question, labels, choice, answer):
    questions = [{"question": question, "options": [{"label": label} for label in labels]}]
    in_result = questions if where == "in-the-result" else None
    if where == "in-the-call":
        set_step_payload(base_dir, CONV, CALL, bytes_field(140, arguments(questions)) + b"\x10\x01trailing")
    set_step_payload(base_dir, CONV, CALL + 1, result("user answered", in_result))

    run_cli(monkeypatch, base_dir, str(CALL), "--choice", choice)

    assert step_payload(base_dir, CONV, CALL + 1) == result(f"A1: {answer}", in_result)


def test_a_cut_off_question_list_is_still_refused(base_dir, monkeypatch, capsys):
    set_step_payload(base_dir, CONV, CALL, b'{"questions": [{"question": "cut')

    with pytest.raises(SystemExit):
        run_cli(monkeypatch, base_dir, str(CALL), "--choice", "1")

    assert "Could not extract 'questions' schema" in capsys.readouterr().err


def test_questions_after_another_key_are_found_too(base_dir, monkeypatch):
    questions = [{"question": "Which?", "options": [{"label": "one"}, {"label": "two"}]}]
    stored = json.dumps({"title": "Pick {one}", "questions": questions}).encode("utf-8")
    set_step_payload(base_dir, CONV, CALL, bytes_field(140, bytes_field(1, bytes_field(2, stored))))

    run_cli(monkeypatch, base_dir, str(CALL), "--choice", "2")

    assert step_payload(base_dir, CONV, CALL + 1) == tool_result_payload("A1: two")
