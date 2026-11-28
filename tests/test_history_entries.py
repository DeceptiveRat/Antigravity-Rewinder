"""
history.jsonl keeps the prompts and commands typed in a session. A rewind removes the entries of what it discards,
and allowed a second of slack before the cut, because a prompt's entry is written just before its step. The slack
was counted from the first discarded step of any kind, so rewinding before a response, which keeps the prompt,
removed that prompt's entry too. The slack now counts only from the first discarded prompt.
"""

import itertools
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from test_forks import CHILD, CONV, base_dir, run_cli  # noqa: F401 (base_dir is a fixture)

START_MS = int(datetime(2026, 10, 19, 5, 10, tzinfo=timezone.utc).timestamp() * 1000)
SECOND_PROMPT = 19


def step_ms(step: int) -> int:
    """When a step of the fixture was created: one second apart, from START_MS."""
    return START_MS + step * 1000


def write_history(base: Path, entries: list[dict]) -> None:
    (base / "history.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")


def read_history(base: Path) -> list[dict]:
    return [json.loads(line) for line in (base / "history.jsonl").read_text(encoding="utf-8").splitlines()]


def entry(display: str, ms: int, conv_id: str = CONV) -> dict:
    return {"conversationId": conv_id, "display": display, "timestamp": ms}


# Entries are written about when their step is: the fixture's own entry has its prompt's exact time
FIRST = entry("first prompt", step_ms(0))
SECOND = entry("second prompt", step_ms(SECOND_PROMPT) + 50)
LATE_COMMAND = entry("/model", step_ms(SECOND_PROMPT) + 300)
OTHER_SESSION = entry("first prompt", step_ms(5), conv_id=CHILD)


@pytest.mark.parametrize("args, kept", [
    pytest.param(["1", "--before-response"], [FIRST, OTHER_SESSION], id="before-a-response-keeps-its-prompt"),
    pytest.param(["16"], [FIRST, OTHER_SESSION], id="regenerating-a-reply"),
    pytest.param(["1", "--replace-text", "NEW"], [FIRST, OTHER_SESSION], id="tool-intervention"),
    pytest.param([str(SECOND_PROMPT)], [FIRST, OTHER_SESSION], id="discarding-a-prompt"),
    pytest.param(["20"], [FIRST, SECOND, LATE_COMMAND, OTHER_SESSION], id="after-the-second-prompt"),
    pytest.param(["21", "--task-status", "failed"], [FIRST, SECOND, LATE_COMMAND, OTHER_SESSION], id="last-step-keeps-everything"),
])
def test_only_the_entries_of_discarded_steps_are_removed(base_dir, monkeypatch, args, kept):
    write_history(base_dir, [FIRST, SECOND, LATE_COMMAND, OTHER_SESSION])

    run_cli(monkeypatch, base_dir, *args)

    assert read_history(base_dir) == kept


def test_a_discarded_prompt_written_just_before_its_step_is_still_removed(base_dir, monkeypatch):
    """Its entry can come up to a second before its step, which a text match alone would miss if the text differs."""
    typed_differently = entry("second   prompt\n", step_ms(SECOND_PROMPT) - 999)
    write_history(base_dir, [FIRST, typed_differently])

    run_cli(monkeypatch, base_dir, str(SECOND_PROMPT))

    assert read_history(base_dir) == [FIRST]


@pytest.mark.parametrize("odd", [
    {"conversationId": CONV, "display": "no time"},
    {"conversationId": CONV, "display": "text time", "timestamp": "soon"},
    {"conversationId": CONV, "timestamp": step_ms(1) - 300},
    {"display": "no conversation", "timestamp": step_ms(3)},
])
def test_entries_that_cannot_be_placed_are_kept(base_dir, monkeypatch, odd):
    write_history(base_dir, [FIRST, odd])

    run_cli(monkeypatch, base_dir, "1", "--before-response")

    assert read_history(base_dir) == [FIRST, odd]


def oracle(entries: list[dict], cut: int) -> list[dict]:
    """Plainly: an entry of this session goes if it was written at or after the first discarded step, or up to a
    second before a discarded prompt, or names one."""
    discarded_prompts = [step for step in (0, SECOND_PROMPT) if step >= cut]
    texts = {"first prompt": 0, "second prompt": SECOND_PROMPT}
    def removed(item):
        if item["conversationId"] != CONV:
            return False
        if item["timestamp"] >= step_ms(cut):
            return True
        if discarded_prompts and item["timestamp"] >= step_ms(discarded_prompts[0]) - 1000:
            return True
        return texts.get(item["display"], -1) in discarded_prompts
    return [item for item in entries if not removed(item)]


COUNTER = itertools.count()
# Times near the steps, where the slack before the cut decides what goes
NEAR_A_STEP = st.builds(lambda step, offset: step_ms(step) + offset, st.sampled_from([0, 1, 15, 16, 18, 19, 20, 21]),
                        st.integers(-1500, 1500))
ENTRIES = st.lists(st.builds(entry, st.sampled_from(["first prompt", "second prompt", "/model", "other"]), NEAR_A_STEP),
                   max_size=6)


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(entries=ENTRIES, cut=st.sampled_from([0, 16, 19, 20]))
def test_any_history_keeps_exactly_what_the_oracle_keeps(base_dir, tmp_path, monkeypatch, entries, cut):
    session = tmp_path / str(next(COUNTER)) / "antigravity-cli"
    shutil.copytree(base_dir, session)
    write_history(session, entries)

    run_cli(monkeypatch, session, str(cut))

    assert read_history(session) == oracle(entries, cut)
