#!/usr/bin/env python3
"""
Antigravity Conversation Rewind Tool

Allows searching conversation artifacts by string to find step indices,
or rewinding conversation state to before a specified step index.
Synchronized with the ACTF pipeline (cli.py) to parse and list all event types
(prompts, responses, tool calls, tool results, thinking blocks, slash commands).
"""

import argparse
import contextlib
import fcntl
import glob
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from itertools import groupby

# Step types used by Antigravity trajectory engine
STEP_TYPE_USER_INPUT = 14
STEP_TYPE_MODEL_RESPONSE = 15

# Size at which Antigravity cuts a transcript into chunk files
CHUNK_SIZE = 102400

# Transcripts and history.jsonl are read and written with errors="surrogateescape": agy appends to them as it goes,
# so a write that stopped part way can leave a line cut inside a character, which must pass through unchanged

# Path resolution relative to repository structure
REAL_FILE = os.path.realpath(__file__)
REAL_DIR = os.path.dirname(REAL_FILE)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Ensure src/ is in sys.path whether executed directly or via symlink
candidate_src = os.path.abspath(os.path.join(REAL_DIR, ".."))
if os.path.isdir(candidate_src) and candidate_src not in sys.path:
    sys.path.insert(0, candidate_src)
local_src = os.path.abspath(os.path.join(SCRIPT_DIR, "src"))
if os.path.isdir(local_src) and local_src not in sys.path:
    sys.path.insert(0, local_src)

# Ensure the module can be resolved under both 'rewinding.Antigravity_Rewind' and 'Antigravity_Rewind'
if __name__ in sys.modules:
    sys.modules.setdefault("rewinding.Antigravity_Rewind", sys.modules[__name__])
    sys.modules.setdefault("Antigravity_Rewind", sys.modules[__name__])

if os.path.isfile(os.path.join(candidate_src, "cli.py")):
    SRC_DIR = candidate_src
    REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
elif os.path.isdir(candidate_src) and os.path.basename(candidate_src) == "src":
    SRC_DIR = candidate_src
    REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
else:
    SRC_DIR = os.path.abspath(".")
    REPO_ROOT = SRC_DIR

DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
CLI_PATH = os.path.join(SRC_DIR, "cli.py")


class SessionInUse(ValueError):
    """agy has the conversation open, so changing it now could be overwritten."""

    def __init__(self, conv_id: str):
        super().__init__(f"agy has conversation {conv_id} open: its presence lock is held. Close it in agy first, "
                         "or the change could be overwritten. Nothing was changed.")


def refuse_if_open(base_dir: str, conv_id: str) -> None:
    """
    agy holds presence/<conversation>.lock with flock while a session is open. Taking the same lock, without waiting,
    tells a running session from a lock file left behind. A lock that cannot be checked counts as held.
    """
    lock_path = os.path.join(base_dir, "presence", f"{conv_id}.lock")
    if not os.path.exists(lock_path):
        return
    try:
        fd = os.open(lock_path, os.O_RDONLY)
    except OSError:
        raise SessionInUse(conv_id)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SessionInUse(conv_id)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def files_in(folder: str, pattern: str) -> list[str]:
    """The files in a folder matching a pattern. The folder's own name is escaped, or [, ], * and ? in it would act as a pattern."""
    return glob.glob(os.path.join(glob.escape(folder), pattern))


@contextlib.contextmanager
def open_database(path: str):
    """Commits on success and always closes. A plain "with sqlite3.connect" commits but leaves the handle open."""
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def resolve_base_dir(target_dir: str) -> str:
    """Finds the antigravity-cli directory."""
    path = os.path.abspath(os.path.expanduser(target_dir))
    if os.path.basename(path) == "antigravity-cli":
        return path
    candidate = os.path.join(path, "antigravity-cli")
    if os.path.isdir(candidate):
        return candidate
    return path


def resume_command(base_dir: str, conv_id: str) -> str:
    """Builds the resume command. agy finds its data under $HOME/.gemini/antigravity-cli, so HOME is what points it at a session."""
    base = os.path.abspath(base_dir)
    layout = os.path.join(".gemini", "antigravity-cli")
    if not base.endswith(os.sep + layout):
        return f'Move this folder to <new home>/{layout}, then run: HOME="<new home>" agy --conversation {conv_id}'
    home = base[:-len(layout) - 1]
    if home == os.path.expanduser("~"):
        return f"agy --conversation {conv_id}"
    return f'HOME="{home}" agy --conversation {conv_id}'


def resolve_dest_base_dir(raw_source: str, raw_dest: str) -> str:
    """Resolves the base directory for the destination based on source structure."""
    if raw_source == raw_dest:
        return resolve_base_dir(raw_dest)
    source_base = resolve_base_dir(raw_source)
    rel_sub = os.path.relpath(source_base, raw_source)
    if rel_sub != ".":
        return os.path.abspath(os.path.join(raw_dest, rel_sub))
    return resolve_base_dir(raw_dest)


def get_conversation_info(base_dir: str, conv_id: str) -> tuple[int, str]:
    """
    Returns (step_count, summary_or_preview) for a conversation.
    Falls back gracefully:
      1. conversation_summaries.db title or preview
      2. First user prompt from transcript or history.jsonl
      3. First slash command or action from history.jsonl or transcript
      4. Empty string
    """
    step_count = None
    summary_text = ""

    # 1. Try reading from conversation_summaries.db
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    if os.path.exists(summary_db_path):
        try:
            with open_database(summary_db_path) as s_conn:
                s_cur = s_conn.cursor()
                row = s_cur.execute(
                    "SELECT step_count, title, preview FROM conversation_summaries WHERE conversation_id = ?",
                    (conv_id,)
                ).fetchone()
                if row:
                    step_count = row[0]
                    title = (row[1] or "").strip()
                    preview = (row[2] or "").strip()
                    summary_text = title or preview
        except Exception:
            pass

    # Step count fallback: query conversations/<conv_id>.db
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    if os.path.exists(conv_db_path):
        try:
            with open_database(conv_db_path) as c_conn:
                c_cur = c_conn.cursor()
                db_count = c_cur.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
                if step_count is None or db_count != 0:
                    step_count = db_count
        except Exception:
            pass

    if step_count is None:
        step_count = 0

    if summary_text:
        return step_count, summary_text

    # 2. Fallback: First prompt, or First command/action
    first_prompt = ""
    first_action = ""

    # Check transcript logs
    transcript_candidates = [
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl"),
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl"),
    ]
    for tp in transcript_candidates:
        if os.path.exists(tp):
            try:
                with open(tp, "r", encoding="utf-8", errors="surrogateescape") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        content = clean_preview(data.get("content", ""))
                        if not first_action and content:
                            first_action = content
                        if data.get("source") == "USER_EXPLICIT" and content:
                            first_prompt = content
                            break
            except Exception:
                pass
            if first_prompt:
                break

    # Check history.jsonl
    hist_path = os.path.join(base_dir, "history.jsonl")
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r", encoding="utf-8", errors="surrogateescape") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("conversationId") == conv_id:
                        display = (data.get("display") or "").strip()
                        htype = data.get("type")
                        if not first_action and display:
                            first_action = display
                        if (htype in ("user_input", "prompt") or (htype is None and not display.startswith("/"))) and display:
                            if not first_prompt:
                                first_prompt = display
                                break
        except Exception:
            pass

    summary_text = first_prompt or first_action or ""
    return step_count, summary_text


def get_conversation_id(base_dir: str, conv_arg: str = None) -> str:
    """Detects or validates the conversation ID."""
    conv_dir = os.path.join(base_dir, "conversations")
    if not os.path.isdir(conv_dir):
        raise FileNotFoundError(f"Conversations directory not found: {conv_dir}")

    db_files = [
        f for f in files_in(conv_dir, "*.db")
        if not f.endswith(("-wal", "-shm"))
    ]
    if not db_files:
        raise FileNotFoundError(f"No conversation database files found in {conv_dir}")

    if conv_arg:
        target_name = conv_arg if conv_arg.endswith(".db") else f"{conv_arg}.db"
        target_path = os.path.join(conv_dir, target_name)
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Specified conversation DB not found: {target_path}")
        return os.path.splitext(os.path.basename(target_path))[0]

    # Auto-detect if only one exists
    if len(db_files) == 1:
        return os.path.splitext(os.path.basename(db_files[0]))[0]

    print("Multiple conversations found. Please specify one with --conv:")
    for f in db_files:
        cid = os.path.splitext(os.path.basename(f))[0]
        count, desc = get_conversation_info(base_dir, cid)
        step_str = f"{count} step" if count == 1 else f"{count} steps"
        if desc:
            print(f"  - {cid} ({step_str}): {clean_preview(desc, max_len=80)}")
        else:
            print(f"  - {cid} ({step_str})")
    sys.exit(1)


def sync_pipeline(base_dir: str, conv_id: str, output_dir: str, force: bool = False) -> str:
    """
    Ensures that output/antigravity/<conv_id>/events.jsonl is up-to-date with base_dir.
    Uses smart caching: skips running cli.py if events.jsonl exists and is newer
    than the source conversation files, unless force=True.
    Returns the path to events.jsonl.
    """
    agent_output_dir = os.path.join(output_dir, "antigravity", conv_id)
    events_path = os.path.join(agent_output_dir, "events.jsonl")

    should_run = force or not os.path.exists(events_path)
    if not should_run:
        events_mtime = os.path.getmtime(events_path)
        sources = [
            os.path.join(base_dir, "conversations", f"{conv_id}.db"),
            os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl"),
            os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl"),
            os.path.join(base_dir, "history.jsonl"),
        ]
        for src in sources:
            if os.path.exists(src) and os.path.getmtime(src) > events_mtime:
                should_run = True
                break

    if should_run:
        if not os.path.isfile(CLI_PATH):
            raise FileNotFoundError(f"Pipeline entrypoint not found at {CLI_PATH}")

        print(f"[Sync] Running cli.py for conversation {conv_id}...")
        cmd = [
            sys.executable,
            CLI_PATH,
            "--antigravity-dir", base_dir,
            "--conversation-id", conv_id,
            "--output", output_dir,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[Warning] cli.py returned code {proc.returncode}", file=sys.stderr)
            if proc.stderr:
                print(proc.stderr.strip(), file=sys.stderr)
            if not os.path.exists(events_path):
                raise RuntimeError(f"Failed to generate {events_path} via cli.py")
        else:
            print(f"[Sync] Pipeline results synchronized to {agent_output_dir}")

    return events_path


def load_events(events_path: str) -> list:
    """Loads all structured events from events.jsonl."""
    if not os.path.exists(events_path):
        return []
    events = []
    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ev = json.loads(line)
                    # Filter out purely synthetic session integrity checkpoints
                    if ev.get("event_type") == "session_integrity_summary":
                        continue
                    events.append(ev)
                except json.JSONDecodeError:
                    continue
    return events


def load_transcript_fallback(base_dir: str, conv_id: str):
    """Fallback loader for raw transcript if events.jsonl is unavailable."""
    log_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs")
    candidates = [
        os.path.join(log_dir, "transcript_full.jsonl"),
        os.path.join(log_dir, "transcript.jsonl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            steps = []
            with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            steps.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            return steps
    return None


def transcript_to_events(raw_steps: list[dict]) -> list[dict]:
    """Converts raw transcript entries into normalized event dicts for list_events."""
    events = []
    for s in raw_steps:
        step_idx = s.get("step_index")
        stype = s.get("type", "")
        content = s.get("content") or ""
        tool_calls = s.get("tool_calls") or []
        thinking = s.get("thinking")

        if "USER" in stype:
            events.append({"step_index": step_idx, "event_type": "prompt", "text": content})
        elif tool_calls:
            for tc in tool_calls:
                tname = tc.get("name", "tool")
                targs = tc.get("args") or {}
                events.append({
                    "step_index": step_idx,
                    "event_type": "tool_call",
                    "tool_name": tname,
                    "tool_input": targs,
                    "command": targs.get("CommandLine") if isinstance(targs, dict) else "",
                    "thinking": thinking,
                })
        elif stype in ("GENERIC", "CODE_ACTION", "RUN_COMMAND") or (s.get("source") == "MODEL" and not content and not tool_calls):
            events.append({"step_index": step_idx, "event_type": "tool_result", "text": content, "tool_output": content})
        elif "SYSTEM" in stype:
            events.append({"step_index": step_idx, "event_type": "native_step", "text": content})
        else:
            events.append({"step_index": step_idx, "event_type": "agent_message", "text": content, "thinking": thinking})
    return events


def command_prefix(base_dir: str | None = None, conv_id: str | None = None) -> str:
    """The start of an example command. With the session named, the command runs as printed from any folder."""
    words = ["python3", "Antigravity_Rewind.py"]
    if base_dir:
        words += ["-d", shlex.quote(os.path.abspath(base_dir))]
    if conv_id:
        words += ["-c", shlex.quote(conv_id)]
    return " ".join(words)


def clean_preview(text: str, max_len: int = 120) -> str:
    """Cleans XML metadata tags and returns a single-line preview."""
    if not text:
        return ""
    cleaned = re.sub(r"<USER_SETTINGS_CHANGE>.*?</USER_SETTINGS_CHANGE>", "", str(text), flags=re.DOTALL)
    cleaned = re.sub(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<\/?USER_REQUEST>", "", cleaned)
    if "<SYSTEM_MESSAGE>" in cleaned:
        m = re.search(r"content=(.*?)(?:<\/SYSTEM_MESSAGE>|$)", cleaned, re.DOTALL)
        if m:
            cleaned = m.group(1)
        else:
            cleaned = re.sub(r"^.*?<SYSTEM_MESSAGE>", "", cleaned, flags=re.DOTALL)
            cleaned = re.sub(r"<\/SYSTEM_MESSAGE>.*$", "", cleaned, flags=re.DOTALL)
    cleaned = " ".join(cleaned.split())
    if max_len is not None and len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


def format_event(event: dict, full: bool = False) -> tuple[str, str]:
    """Returns (label, preview) for a normalized event."""
    max_len = None if full else 120
    etype = event.get("event_type", "UNKNOWN")
    text = event.get("text", "")

    if etype == "prompt":
        return "PROMPT", clean_preview(text, max_len=max_len)

    elif etype == "agent_message":
        return "RESPONSE", clean_preview(text, max_len=max_len)

    elif etype == "tool_call":
        tool_name = event.get("tool_name", "tool")
        label = f"TOOL CALL: {tool_name}"
        if tool_name == "run_command":
            cmd = event.get("command") or (event.get("tool_input") or {}).get("CommandLine", "")
            cwd = (event.get("tool_input") or {}).get("Cwd")
            preview = f"$ {cmd}" + (f" (cwd: {cwd})" if cwd else "")
        elif tool_name in ("view_file", "read_file", "write_to_file", "write_file", "replace_file_content", "edit_file"):
            paths = event.get("target_paths") or []
            path_str = ", ".join(paths) if paths else (event.get("tool_input") or {}).get("TargetFile") or (event.get("tool_input") or {}).get("Path") or (event.get("tool_input") or {}).get("AbsolutePath", "")
            preview = path_str
        elif tool_name == "ask_question":
            preview = clean_preview(text or str(event.get("tool_input", "")), max_len=max_len)
        else:
            args = event.get("tool_input")
            if isinstance(args, dict):
                summary = args.get("toolSummary") or args.get("toolAction")
                preview = summary if (summary and not full) else clean_preview(json.dumps(args, ensure_ascii=False), max_len=max_len)
            else:
                preview = clean_preview(str(args or ""), max_len=max_len)
        return label, preview

    elif etype == "tool_result":
        tool_name = event.get("tool_name")
        label = f"TOOL RESULT: {tool_name}" if tool_name else "TOOL RESULT"
        status = event.get("status")
        out_text = event.get("tool_output") or text or ""
        status_prefix = f"[{status}] " if status and status != "DONE" else ""
        return label, status_prefix + clean_preview(out_text, max_len=max_len)

    elif etype == "agent_question":
        return "QUESTION", clean_preview(text, max_len=max_len)

    elif etype == "user_answer":
        return "USER ANSWER", clean_preview(text, max_len=max_len)

    elif etype == "slash_command":
        return "SLASH CMD", clean_preview(text, max_len=max_len)

    elif etype == "command_execution":
        return "SHELL CMD", clean_preview(event.get("command") or text, max_len=max_len)

    elif etype == "parse_error":
        return "PARSE ERROR", clean_preview(text, max_len=max_len)

    elif etype == "native_step":
        if "sender=" in text:
            m = re.search(r"sender=([0-9a-fA-F-]{36})", text)
            if m:
                return "SUBAGENT REPORT", clean_preview(text, max_len=max_len)
            elif "task-" in text:
                return "TASK NOTIFICATION", clean_preview(text, max_len=max_len)
            elif "sender=system" in text:
                return "SYSTEM MESSAGE", clean_preview(text, max_len=max_len)
        return "NATIVE STEP", clean_preview(text, max_len=max_len)

    return etype.upper(), clean_preview(text, max_len=max_len)


def get_step_items(step_events: list[dict], full: bool = False) -> list[tuple[str, str]]:
    """Extracts (label, preview) tuples for all sub-actions in a step group."""
    items = []
    thinking_shown = False
    max_len = None if full else 120
    for ev in step_events:
        thinking = ev.get("thinking")
        if thinking and not thinking_shown:
            items.append(("THINKING", clean_preview(thinking, max_len=max_len)))
            thinking_shown = True
        label, preview = format_event(ev, full=full)
        items.append((label, preview))
    return items


def list_events(events: list[dict], conv_id: str, full: bool = False, base_dir: str | None = None):
    """Lists all conversation steps hierarchically from parsed events using Option 4 grouping."""
    print(f"\nConversation steps ({conv_id}):\n")

    step_groups = []
    for step_idx, group in groupby(events, key=lambda ev: ev.get("step_index")):
        step_groups.append((step_idx, list(group)))

    i = 0
    turn_count = 0
    n = len(step_groups)

    while i < n:
        step_idx, step_events = step_groups[i]

        if step_idx is None:
            for ev in step_events:
                label, preview = format_event(ev, full=full)
                print(f"  [Timeline] [{label}] (non-rewindable): {preview}")
            i += 1
            continue

        # 1. Turn / Prompt Header
        prompt_ev = next((ev for ev in step_events if ev.get("event_type") == "prompt"), None)
        if prompt_ev:
            turn_count += 1
            preview = clean_preview(prompt_ev.get("text") or "", max_len=None if full else 120)
            print(f"  ======================================================================")
            print(f"  [>> REWIND TARGET: Step {step_idx}] (Turn {turn_count} Prompt)")
            print(f"    Step {step_idx:2d} [PROMPT]: {preview}")
            for ev in step_events:
                if ev is not prompt_ev:
                    label, p = format_event(ev, full=full)
                    print(f"      [{label}]: {p}")
            print()
            i += 1
            continue

        # 2. Tool Call (and check for paired Tool Result at step_idx + 1)
        tool_call_ev = next((ev for ev in step_events if ev.get("event_type") == "tool_call"), None)
        if tool_call_ev:
            tool_name = tool_call_ev.get("tool_name", "tool")
            _, call_preview = format_event(tool_call_ev, full=full)

            paired_result_ev = None
            next_step_idx = None
            if i + 1 < n:
                candidate_idx, candidate_events = step_groups[i + 1]
                res_ev = next((ev for ev in candidate_events if ev.get("event_type") == "tool_result"), None)
                if res_ev:
                    paired_result_ev = res_ev
                    next_step_idx = candidate_idx

            print(f"    [>> REWIND TARGET: Step {step_idx}] Tool: {tool_name}")

            items = []
            thinking = tool_call_ev.get("thinking")
            for ev in step_events:
                th = ev.get("thinking")
                if th and not thinking:
                    thinking = th
            if thinking:
                items.append(("THINKING", clean_preview(thinking, max_len=None if full else 120)))

            if paired_result_ev:
                items.append((f"Step {step_idx:2d} [CALL  ]", call_preview))
                _, res_preview = format_event(paired_result_ev, full=full)
                items.append((f"Step {next_step_idx:2d} [RESULT]", res_preview))
                for j, (label, preview) in enumerate(items):
                    is_last = (j == len(items) - 1)
                    prefix = "      └─ " if is_last else "      ├─ "
                    print(f"{prefix}{label}: {preview}")
                print()
                i += 2
                continue
            else:
                raw_items = get_step_items(step_events, full=full)
                if len(raw_items) > 1:
                    print(f"      Step {step_idx:2d}:")
                    for j, (label, preview) in enumerate(raw_items):
                        is_last = (j == len(raw_items) - 1)
                        prefix = "        └─ " if is_last else "        ├─ "
                        print(f"{prefix}[{label}]: {preview}")
                else:
                    print(f"      └─ Step {step_idx:2d} [CALL  ]: {call_preview}")
                print()
                i += 1
                continue

        # 3. Subagent report or task notification
        subagent_ev = next((ev for ev in step_events if "sender=" in (ev.get("text") or "")), None)
        if subagent_ev:
            label, preview = format_event(subagent_ev, full=full)
            target_name = "Subagent Report" if label == "SUBAGENT REPORT" else "Background Task Notification"
            print(f"    [>> REWIND TARGET: Step {step_idx}] {target_name}")
            print(f"      Step {step_idx:2d} [{label}]: {preview}\n")
            i += 1
            continue

        # 4. Standard Response or other standalone step
        items = get_step_items(step_events, full=full)
        if len(items) == 1:
            label, preview = items[0]
            print(f"    Step {step_idx:2d} [{label}]: {preview}\n")
        else:
            print(f"    Step {step_idx:2d}:")
            for j, (label, preview) in enumerate(items):
                is_last = (j == len(items) - 1)
                prefix = "      └─ " if is_last else "      ├─ "
                print(f"{prefix}[{label}]: {preview}")
            print()
        i += 1

    print("To rewind to before any step, run with its step number, for example:")
    # A prompt makes the example, because rewinding to one needs no other option
    valid_indices = [e.get("step_index") for e in events if e.get("step_index") is not None]
    prompt_indices = [e.get("step_index") for e in events if e.get("step_index") is not None and e.get("event_type") == "prompt"]
    example_step = (prompt_indices or valid_indices or [1])[-1]
    print(f"  {command_prefix(base_dir, conv_id)} {example_step}\n")


# How a search names each kind of step, in the words --list uses
STEP_LABELS = {"prompt": "PROMPT", "model_response": "RESPONSE", "tool_result": "TOOL RESULT", "subagent_report": "SUBAGENT REPORT",
               "task_notification": "TASK NOTIFICATION", "system_message": "SYSTEM MESSAGE"}


def step_label(base_dir: str, conv_id: str, step: int) -> str:
    """What a step is, read from the database, which knows it better than the transcript's type names."""
    try:
        category, detail = detect_step_info(base_dir, conv_id, step)
    except (ValueError, OSError, sqlite3.Error):
        return "STEP"
    if category.startswith("tool_call_"):
        return f"TOOL CALL: {detail}"
    return STEP_LABELS.get(category, "STEP")


def search_events(events: list[dict], query: str, conv_id: str | None = None, base_dir: str | None = None):
    """Searches across all events (prompts, responses, tool calls, results, thinking)."""
    query_lower = query.lower()
    matches = []

    for ev in events:
        step_idx = ev.get("step_index")
        label, preview = format_event(ev)

        # Fields to search
        search_targets = [
            preview,
            ev.get("text") or "",
            ev.get("command") or "",
            ev.get("tool_name") or "",
            ev.get("tool_output") or "",
            ev.get("thinking") or "",
            str(ev.get("target_paths") or ""),
            str(ev.get("tool_input") or ""),
        ]

        matched = any(query_lower in t.lower() for t in search_targets if t)
        if matched:
            matches.append((step_idx, label, preview, ev))

    if not matches:
        print(f"No steps or events found matching query: '{query}'")
        return

    print(f"\nFound {len(matches)} matching event(s) for query: '{query}':\n")
    first_rewindable_step = None
    for step_idx, label, preview, ev in matches:
        if step_idx is not None:
            if first_rewindable_step is None:
                first_rewindable_step = step_idx
            print(f"  Step {step_idx:2d} [{label}]: {preview}")
        else:
            print(f"  [Timeline] [{label}] (non-rewindable): {preview}")

    if first_rewindable_step is not None:
        print(f"\nTo rewind to before any step, rerun with its step number, for example:")
        print(f"  {command_prefix(base_dir, conv_id)} {first_rewindable_step}\n")
    else:
        print(f"\nNone of the matching events have a rewindable step index.\n")


def show_step(base_dir: str, conv_id: str, target_step: int):
    """
    Detailed, untruncated pretty printing of a specific step index.
    Displays step metadata, raw content, paired tool call/result context,
    associated file artifacts, and actionable intervention examples.
    """
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    transcript_full_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    steps_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps")
    messages_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")

    # 1. Step classification & existence check in DB
    category = "unknown"
    detail = None
    row_target = None
    if os.path.exists(conv_db_path):
        try:
            with open_database(conv_db_path) as conn:
                row_target = conn.execute(
                    "SELECT idx, step_type, status, metadata, step_payload FROM steps WHERE idx = ?",
                    (target_step,)
                ).fetchone()
        except Exception:
            pass

    try:
        category, detail = detect_step_info(base_dir, conv_id, target_step)
    except Exception:
        pass

    # 2. Extract transcript details
    raw_step_data = None
    src_tf = transcript_full_path if os.path.exists(transcript_full_path) else transcript_compact_path
    if os.path.exists(src_tf):
        with open(src_tf, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    if d.get("step_index") == target_step:
                        raw_step_data = d
                        break
                except Exception:
                    pass

    if not row_target and not raw_step_data:
        print(f"Error: Step {target_step} was not found in conversation {conv_id}.", file=sys.stderr)
        return

    created_at = (raw_step_data or {}).get("created_at") or "Unknown"
    source = (raw_step_data or {}).get("source") or "Unknown"
    step_type_name = (raw_step_data or {}).get("type") or (f"Type {row_target[1]}" if row_target else "Unknown")
    content = (raw_step_data or {}).get("content", "")
    tool_calls = (raw_step_data or {}).get("tool_calls", [])
    thinking = (raw_step_data or {}).get("thinking", "")

    display_content = content
    if category == "prompt" and content:
        display_content = re.sub(r"<USER_SETTINGS_CHANGE>.*?</USER_SETTINGS_CHANGE>", "", display_content, flags=re.DOTALL)
        display_content = re.sub(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", "", display_content, flags=re.DOTALL)
        display_content = re.sub(r"<\/?USER_REQUEST>", "", display_content).strip()

    title = f"Step {target_step}: {step_type_name}"
    if category == "prompt":
        title = f"Step {target_step}: PROMPT (User Input)"
    elif category == "tool_result":
        title = f"Step {target_step}: TOOL RESULT"
    elif category.startswith("tool_call_"):
        tname = detail or "tool"
        title = f"Step {target_step}: TOOL CALL ({tname})"
    elif category == "subagent_report":
        title = f"Step {target_step}: SUBAGENT REPORT ({detail or 'subagent'})"
    elif category == "task_notification":
        title = f"Step {target_step}: BACKGROUND TASK NOTIFICATION ({detail or 'task'})"
    elif category == "model_response":
        title = f"Step {target_step}: MODEL RESPONSE"

    print("=" * 80)
    print(title)
    print("=" * 80)
    print(f"Category:     {category}")
    print(f"Timestamp:    {created_at}")
    print(f"Source:       {source}")

    if category == "tool_result" and target_step > 0:
        parent_step = target_step - 1
        p_cat, p_tool = detect_step_info(base_dir, conv_id, parent_step)
        print(f"Paired Call:  Step {parent_step} ({p_tool or p_cat})")
    elif category.startswith("tool_call_"):
        next_step = target_step + 1
        try:
            n_cat, _ = detect_step_info(base_dir, conv_id, next_step)
        except ValueError:
            # A tool call can be the last step, with its result not written yet
            n_cat = None
        if n_cat == "tool_result":
            print(f"Paired Res:   Step {next_step} (tool_result)")

    artifacts = []
    task_id = None
    if detail and "task-" in str(detail):
        m_t = re.search(r"task-\d+", str(detail))
        if m_t:
            task_id = m_t.group(0)
    if not task_id and content:
        m_t = re.search(r"task-\d+", content)
        if m_t:
            task_id = m_t.group(0)
    if not task_id and tool_calls:
        for tc in tool_calls:
            args = tc.get("args", {})
            if isinstance(args, dict):
                tid = args.get("TaskId") or args.get("task_id")
                if tid and "task-" in str(tid):
                    m_t = re.search(r"task-\d+", str(tid))
                    if m_t:
                        task_id = m_t.group(0)
                        break

    if task_id:
        task_log = os.path.join(tasks_dir, f"{task_id}.log")
        if os.path.exists(task_log):
            sz = os.path.getsize(task_log)
            artifacts.append(f"Task Log: .system_generated/tasks/{task_id}.log ({sz} bytes)")

    step_artifact_dir = os.path.join(steps_dir, str(target_step))
    if os.path.isdir(step_artifact_dir):
        files = os.listdir(step_artifact_dir)
        if files:
            flist = ", ".join(files)
            artifacts.append(f"Step Directory: .system_generated/steps/{target_step}/ [{flist}]")

    if os.path.isdir(messages_dir):
        for mf in files_in(messages_dir, "*.json"):
            if os.path.basename(mf) == "read.json":
                continue
            try:
                with open(mf, "r", encoding="utf-8") as f:
                    md = json.load(f)
                    if md.get("sender") == detail or (task_id and task_id in str(md.get("sender", ""))):
                        artifacts.append(f"Message JSON: .system_generated/messages/{os.path.basename(mf)}")
                        break
            except Exception:
                pass

    if artifacts:
        print("Artifacts:    " + "\n              ".join(artifacts))

    if tool_calls:
        print("\n--- Tool Calls -----------------------------------------------------------------")
        for idx, tc in enumerate(tool_calls):
            t_name = tc.get("name", "tool")
            t_args = tc.get("args", {})
            print(f"[{idx + 1}] Tool: {t_name}")
            if isinstance(t_args, dict):
                try:
                    pretty_args = json.dumps(t_args, indent=2, ensure_ascii=False)
                    print(f"Arguments:\n{pretty_args}")
                except Exception:
                    print(f"Arguments: {t_args}")
            else:
                print(f"Arguments: {t_args}")

    if thinking:
        print("\n--- Thinking -------------------------------------------------------------------")
        print(thinking.strip())

    if display_content:
        print("\n--- Raw Content (Untruncated) --------------------------------------------------")
        print(display_content.rstrip())
        print("--------------------------------------------------------------------------------")

    run = command_prefix(base_dir, conv_id)
    print("\nIntervention Hints:")
    if category == "prompt":
        print(f"  Rewind to before this prompt:")
        print(f"    {run} {target_step}")
    elif category == "tool_result":
        parent = target_step - 1
        p_cat, p_tool = detect_step_info(base_dir, conv_id, parent)
        print(f"  Target Step {parent} (Tool Call) to modify this result:")
        if p_cat == "tool_call_task":
            print(f"    {run} {parent} --task-status finished --task-exit-code 0 --task-output \"...\"")
        elif p_tool == "read_url_content":
            print(f"    {run} {parent} --simulate-error 404")
            print(f"    {run} {parent} --replace-web-content \"...\"")
        elif p_cat == "tool_call_command" or p_tool in ("run_command", "send_command_input"):
            print(f"    {run} {parent} --simulate-error 1 --error-output \"...\"")
        elif p_tool == "ask_question":
            print(f"    {run} {parent} --choice 1")
        print(f"    {run} {parent} --replace-old \"<original substring>\" --replace-new \"<new text>\"")
    elif category == "task_notification":
        print(f"  Target Step {target_step} (Task Notification):")
        print(f"    {run} {target_step} --task-status failed --task-exit-code 1 --task-output \"...\"")
        print(f"    {run} {target_step} --task-status cancelled")
        print(f"    {run} {target_step} --replace-old \"<original substring>\" --replace-new \"<new text>\"")
    elif category == "subagent_report":
        print(f"  Target Step {target_step} (Subagent Report):")
        print(f"    {run} {target_step} --subagent-exit crash --subagent-error-msg \"...\"")
        print(f"    {run} {target_step} --subagent-exit complete")
        print(f"    {run} {target_step} --replace-old \"<original substring>\" --replace-new \"<new text>\"")
    elif category.startswith("tool_call_"):
        print(f"  Target Step {target_step} (Tool Call):")
        print(f"    {run} {target_step} --before-response")
        if category == "tool_call_task":
            print(f"    {run} {target_step} --task-status finished --task-exit-code 0 --task-output \"...\"")
        elif detail == "read_url_content":
            print(f"    {run} {target_step} --simulate-error 404")
        elif category == "tool_call_command" or detail in ("run_command", "send_command_input"):
            print(f"    {run} {target_step} --simulate-error 1 --error-output \"...\"")
        elif detail == "ask_question":
            print(f"    {run} {target_step} --choice 1")
        print(f"    {run} {target_step} --replace-old \"<original substring>\" --replace-new \"<new text>\"")
    else:
        print(f"  Rewind to before this step:")
        print(f"    {run} {target_step}")
    print("=" * 80 + "\n")


def truncate_lines(lines, target_step: int) -> tuple[list[str], int]:
    """Keeps only records with step_index < target_step. Returns the kept lines and the number removed."""
    kept = []
    removed = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            idx = data.get("step_index")
            if idx is not None and idx >= target_step:
                removed += 1
                continue
            kept.append(line if line.endswith("\n") else line + "\n")
        except Exception:
            kept.append(line if line.endswith("\n") else line + "\n")
    return kept, removed


def modify_or_truncate_lines(lines, cutoff_step: int, modify_step: int = None, old_str: str = None,
                             new_str: str = None, dry_run: bool = False,
                             whole_result: bool = False) -> tuple[list[str], int]:
    """
    Keeps lines with step_index <= cutoff_step, removing any lines with step_index > cutoff_step.
    If modify_step is specified, updates content for that step using update_transcript_content.
    """
    kept = []
    removed = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            idx = data.get("step_index")
            if idx is not None and idx > cutoff_step:
                removed += 1
                continue
            if idx is not None and idx == modify_step and not dry_run:
                # With no text change, such as a web page replaced in content.md only, the result stays as it is
                if old_str is not None or new_str is not None:
                    content = data.get("content", "")
                    data["content"] = update_transcript_content(content, old_str, new_str or "", whole_result)
                if data.get("status") == "RUNNING":
                    data["status"] = "DONE"
                if "completed_at" not in data or not data.get("completed_at"):
                    data["completed_at"] = data.get("created_at")
                if "tool_calls" in data and isinstance(data["tool_calls"], list) and old_str:
                    for tc in data["tool_calls"]:
                        args = tc.get("args", {})
                        if isinstance(args, dict):
                            for k, v in args.items():
                                if isinstance(v, str) and old_str in v:
                                    args[k] = v.replace(old_str, new_str or "")
                line = json.dumps(data, ensure_ascii=False) + "\n"
            kept.append(line if line.endswith("\n") else line + "\n")
        except Exception:
            kept.append(line if line.endswith("\n") else line + "\n")
    return kept, removed


def count_or_truncate_jsonl(path: str, target_step: int, dry_run: bool = False) -> int:
    """Keeps only records with step_index < target_step. Returns number of removed lines."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
        kept, removed = truncate_lines(f, target_step)
    if not dry_run:
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept)
    return removed


def modify_or_truncate_jsonl(path: str, cutoff_step: int, modify_step: int = None,
                              old_str: str = None, new_str: str = None, dry_run: bool = False,
                              whole_result: bool = False) -> int:
    """Applies modify_or_truncate_lines to a transcript file. Returns number of removed lines."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
        kept, removed = modify_or_truncate_lines(f, cutoff_step, modify_step, old_str, new_str, dry_run, whole_result)
    if not dry_run:
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept)
    return removed


def rewrite_chunks(chunks_dir: str, edit_lines, dry_run: bool = False) -> tuple[int, int]:
    """
    Applies edit_lines to a chunk folder. Antigravity cuts a transcript into pieces of exactly CHUNK_SIZE bytes,
    so a piece can start in the middle of a line or even of a character. Only the whole folder, read in order,
    is a list of lines, and it is written back cut the same way. Returns (removed_lines, deleted_files).
    """
    if not os.path.isdir(chunks_dir):
        return 0, 0
    files = sorted(files_in(chunks_dir, "*.jsonl"))
    if not files:
        return 0, 0
    data = bytearray()
    for chunk_file in files:
        with open(chunk_file, "rb") as f:
            data += f.read()
    # surrogateescape carries damaged bytes through unchanged, as they may be a line still being written
    text = bytes(data).decode("utf-8", errors="surrogateescape")
    kept, removed = edit_lines(io.StringIO(text, newline="\n"))
    new_data = "".join(kept).encode("utf-8", errors="surrogateescape")
    pieces = [new_data[start:start + CHUNK_SIZE] for start in range(0, len(new_data), CHUNK_SIZE)]
    deleted_files = max(0, len(files) - len(pieces))
    if not dry_run and new_data != data:
        names = [f"{number:08d}.jsonl" for number in range(len(pieces))]
        for name, piece in zip(names, pieces):
            with open(os.path.join(chunks_dir, name), "wb") as f:
                f.write(piece)
        for chunk_file in files:
            if os.path.basename(chunk_file) not in names:
                os.remove(chunk_file)
    return removed, deleted_files


def count_or_truncate_chunks(chunks_dir: str, target_step: int, dry_run: bool = False) -> tuple[int, int]:
    """Truncates chunk files. Returns (removed_lines, deleted_files)."""
    return rewrite_chunks(chunks_dir, lambda lines: truncate_lines(lines, target_step), dry_run)


def modify_or_truncate_chunks(chunks_dir: str, cutoff_step: int, modify_step: int = None,
                              old_str: str = None, new_str: str = None, dry_run: bool = False,
                              whole_result: bool = False) -> tuple[int, int]:
    """Truncates chunk files keeping steps <= cutoff_step. Returns (removed_lines, deleted_files)."""
    return rewrite_chunks(
        chunks_dir,
        lambda lines: modify_or_truncate_lines(lines, cutoff_step, modify_step, old_str, new_str, dry_run, whole_result),
        dry_run
    )


def discarded_timeline(transcript_path: str, first_discarded: int) -> tuple[int | None, int | None, set[str]]:
    """
    Reads from the transcript when the discarded steps begin: the time of the first discarded step, the time of the
    first discarded prompt, and the text of the discarded prompts. Times are in milliseconds, or None if unknown.
    """
    cutoff_ms = prompt_cutoff_ms = None
    rewound_prompts = set()
    if not transcript_path or not os.path.exists(transcript_path):
        return cutoff_ms, prompt_cutoff_ms, rewound_prompts
    with open(transcript_path, "r", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            idx = data.get("step_index") if isinstance(data, dict) else None
            if not isinstance(idx, int) or idx < first_discarded:
                continue
            created_ms = None
            created_at = data.get("created_at")
            if isinstance(created_at, str) and created_at:
                try:
                    created_ms = int(datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp() * 1000)
                except ValueError:
                    pass
            if cutoff_ms is None:
                cutoff_ms = created_ms
            if data.get("source") == "USER_EXPLICIT":
                if prompt_cutoff_ms is None:
                    prompt_cutoff_ms = created_ms
                p_text = clean_preview(data.get("content", ""))
                if p_text:
                    rewound_prompts.add(p_text)
    return cutoff_ms, prompt_cutoff_ms, rewound_prompts


def count_or_filter_history(history_path: str, conv_id: str, cutoff_ms: int, rewound_prompts: set, dry_run: bool = False,
                            prompt_cutoff_ms: int | None = None) -> int:
    """
    Removes history entries for conv_id that occurred at or after the cut, or that name a discarded prompt. A
    prompt's entry is written up to a second before its step, so entries that close before the first discarded
    prompt go too. Only a prompt's: counted from the cut itself, it removed the entry of a prompt that stays.
    """
    if not os.path.exists(history_path):
        return 0
    kept = []
    removed = 0
    with open(history_path, "r", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                cid = data.get("conversationId")
                ts = data.get("timestamp")
                display = data.get("display", "").strip()

                is_rewound_entry = False
                if cid == conv_id:
                    placed = isinstance(ts, (int, float)) and not isinstance(ts, bool)
                    if placed and cutoff_ms is not None and ts >= cutoff_ms:
                        is_rewound_entry = True
                    elif placed and prompt_cutoff_ms is not None and ts >= prompt_cutoff_ms - 1000:
                        is_rewound_entry = True
                    elif display and display in rewound_prompts:
                        is_rewound_entry = True

                if is_rewound_entry:
                    removed += 1
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
            except Exception:
                kept.append(line if line.endswith("\n") else line + "\n")

    if not dry_run:
        with open(history_path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept)
    return removed


def prune_orphan_read_json(messages_dir: str) -> int:
    """
    Scans read.json in messages_dir and removes keys whose corresponding
    <msg_uuid>.json file does not exist on disk. Returns count of pruned keys.
    """
    read_json_path = os.path.join(messages_dir, "read.json")
    if not os.path.exists(read_json_path):
        return 0
    try:
        with open(read_json_path, "r", encoding="utf-8") as f:
            read_data = json.load(f)
        if not isinstance(read_data, dict):
            return 0
        orig_len = len(read_data)
        existing_ids = {
            os.path.splitext(os.path.basename(p))[0]
            for p in files_in(messages_dir, "*.json")
            if os.path.basename(p) != "read.json"
        }
        cleaned_data = {k: v for k, v in read_data.items() if k in existing_ids}
        if len(cleaned_data) != orig_len:
            with open(read_json_path, "w", encoding="utf-8") as f:
                json.dump(cleaned_data, f)
            return orig_len - len(cleaned_data)
    except Exception:
        pass
    return 0


def kept_message_ids(cur: sqlite3.Cursor, last_kept_step: int) -> set[str]:
    """The message IDs that kept steps name. Their message files belong to steps that stay, whenever they were written."""
    ids = set()
    for (payload,) in cur.execute("SELECT step_payload FROM steps WHERE step_type = 101 AND idx <= ?", (last_kept_step,)).fetchall():
        msg_id = extract_subagent_msg_info(payload or b"")[0]
        if msg_id:
            ids.add(msg_id)
    return ids


def discarded_message_ids(cur: sqlite3.Cursor, last_kept_step: int) -> set[str]:
    """The message IDs that steps after the cut name: the messages those steps delivered."""
    ids = set()
    for (payload,) in cur.execute("SELECT step_payload FROM steps WHERE step_type = 101 AND idx > ?", (last_kept_step,)).fetchall():
        msg_id = extract_subagent_msg_info(payload or b"")[0]
        if msg_id:
            ids.add(msg_id)
    return ids


def undelivered_marker(messages_dir: str, msg_id: str) -> str:
    """agy keeps an empty file named by the message's ID in messages/undelivered for each message not yet delivered."""
    return os.path.join(messages_dir, "undelivered", msg_id)


def message_fate(path: str, cutoff_ms: int, keep_ids: set[str], redeliver_ids: set[str]) -> str | None:
    """
    What a rewind does with a message file: None keeps it as it is, "redeliver" puts it back to be delivered, and
    "remove" deletes it. A kept step's message stays. A message that a discarded step delivered, sent before the cut,
    was waiting at the cut, so it goes back. Any other message goes if it was written from a second before the cut.
    """
    msg_id = os.path.splitext(os.path.basename(path))[0]
    if msg_id in keep_ids:
        return None
    written_ms = os.path.getmtime(path) * 1000
    if msg_id in redeliver_ids and written_ms < cutoff_ms:
        return "redeliver"
    if written_ms >= cutoff_ms - 1000:
        return "remove"
    return None


def settle_message_files(messages_dir: str, cutoff_ms: int, keep_ids: set[str] = frozenset(),
                         redeliver_ids: set[str] = frozenset(), keep_files=(), dry_run: bool = False) -> tuple[int, list[str]]:
    """
    Applies message_fate to every message file. A removed message loses its marker too, and a message put back gets
    an empty marker with the message's own time. Returns how many were removed, and the IDs put back.
    """
    removed, put_back = 0, []
    kept_paths = {os.path.abspath(path) for path in keep_files if path}
    for m_path in files_in(messages_dir, "*.json"):
        if os.path.basename(m_path) == "read.json" or os.path.abspath(m_path) in kept_paths:
            continue
        msg_id = os.path.splitext(os.path.basename(m_path))[0]
        marker = undelivered_marker(messages_dir, msg_id)
        try:
            fate = message_fate(m_path, cutoff_ms, keep_ids, redeliver_ids)
            if fate == "remove":
                removed += 1
                if not dry_run:
                    os.remove(m_path)
                    if os.path.isfile(marker):
                        os.remove(marker)
            elif fate == "redeliver":
                put_back.append(msg_id)
                if not dry_run:
                    os.makedirs(os.path.dirname(marker), exist_ok=True)
                    if not os.path.exists(marker):
                        open(marker, "wb").close()
                    written = os.path.getmtime(m_path)
                    os.utime(marker, (written, written))
        except OSError:
            pass
    return removed, put_back


def unmark_read(messages_dir: str, msg_ids: list[str]) -> None:
    """Takes messages out of read.json, which leaves out a message until it is read. A damaged record stays as it is."""
    read_json_path = os.path.join(messages_dir, "read.json")
    if not msg_ids or not os.path.exists(read_json_path):
        return
    try:
        with open(read_json_path, "r", encoding="utf-8") as f:
            read_data = json.load(f)
    except (OSError, ValueError):
        return
    if isinstance(read_data, dict) and any(msg_id in read_data for msg_id in msg_ids):
        with open(read_json_path, "w", encoding="utf-8") as f:
            json.dump({key: value for key, value in read_data.items() if key not in msg_ids}, f)


def report_put_back(count: int, dry_run: bool, what: str = "message(s)") -> None:
    if count:
        lead = "[DRY-RUN] Would put back" if dry_run else "  - Put back"
        print(f"{lead} {count} {what} sent before this point but delivered after it, so a resumed session delivers them again.")


def purge_messages_after_cut(messages_dir: str, cutoff_ms: int | None, keep_file: str | None = None,
                             keep_ids: set[str] = frozenset(), redeliver_ids: set[str] = frozenset(),
                             dry_run: bool = False) -> int:
    """
    Settles the message files at the cut (see message_fate), and returns how many were removed. read.json only
    records which messages were read, so it stays, losing the entries of messages removed or put back.
    """
    if not os.path.isdir(messages_dir) or cutoff_ms is None:
        return 0
    removed, put_back = settle_message_files(messages_dir, cutoff_ms, keep_ids, redeliver_ids, [keep_file], dry_run)
    if not dry_run:
        unmark_read(messages_dir, put_back)
        prune_orphan_read_json(messages_dir)
    report_put_back(len(put_back), dry_run)
    return removed


def remove_future_subagents(base_dir: str, conv_id: str, last_kept_step: int, dry_run: bool = False) -> int:
    """
    Removes the records of subagents spawned after the cut, which for the rewound agent have not happened.
    A record with no usable spawn step stays, because removing it would be a guess. Returns how many were removed.
    """
    subagents_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "subagents")
    removed = 0
    for path in files_in(subagents_dir, "*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                spawn_step = json.load(f).get("spawnStepIndex")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(spawn_step, int) and not isinstance(spawn_step, bool) and spawn_step > last_kept_step:
            removed += 1
            if not dry_run:
                os.remove(path)
    if removed:
        if dry_run:
            print(f"[DRY-RUN] Would remove {removed} record(s) of subagents spawned after this point.")
        else:
            print(f"  - Removed {removed} record(s) of subagents spawned after this point.")
    return removed


def decode_varint(data: bytes, offset: int) -> tuple[int, int]:
    """Decodes a protobuf varint starting at offset."""
    res = 0
    shift = 0
    n = len(data)
    while offset < n:
        b = data[offset]
        offset += 1
        res |= (b & 0x7f) << shift
        shift += 7
        if not (b & 0x80):
            return res, offset
    raise ValueError("Truncated varint")


def encode_varint(val: int) -> bytes:
    """Encodes an integer into a protobuf varint."""
    res = bytearray()
    while True:
        b = val & 0x7f
        val >>= 7
        if val:
            res.append(b | 0x80)
        else:
            res.append(b)
            break
    return bytes(res)


def parse_fields(data: bytes) -> list[tuple[int, int, any]]:
    """Parses raw protobuf bytes into a list of (field_num, wire_type, val)."""
    offset = 0
    fields = []
    n = len(data)
    while offset < n:
        tag, offset = decode_varint(data, offset)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 0:
            raise ValueError(f"Invalid field number 0 at offset {offset}")
        if wt == 0:
            val, offset = decode_varint(data, offset)
            fields.append((fn, wt, val))
        elif wt == 1:
            if offset + 8 > n:
                raise ValueError("Unexpected EOF in 64-bit field")
            fields.append((fn, wt, data[offset:offset + 8]))
            offset += 8
        elif wt == 2:
            length, offset = decode_varint(data, offset)
            if length < 0 or offset + length > n:
                raise ValueError("Unexpected EOF in length-delimited field")
            fields.append((fn, wt, data[offset:offset + length]))
            offset += length
        elif wt == 5:
            if offset + 4 > n:
                raise ValueError("Unexpected EOF in 32-bit field")
            fields.append((fn, wt, data[offset:offset + 4]))
            offset += 4
        else:
            raise ValueError(f"Unknown wire type {wt}")
    return fields


def serialize_fields(fields: list[tuple[int, int, any]]) -> bytes:
    """Serializes a list of (field_num, wire_type, val) back to bytes."""
    out = bytearray()
    for fn, wt, val in fields:
        tag = (fn << 3) | wt
        out.extend(encode_varint(tag))
        if wt == 0:
            out.extend(encode_varint(val))
        elif wt in (1, 5):
            out.extend(val)
        elif wt == 2:
            out.extend(encode_varint(len(val)))
            out.extend(val)
    return bytes(out)


def replace_in_bytes(data: bytes, old_bytes: bytes, new_bytes: bytes) -> tuple[bytes, int]:
    """
    Recursively walks protobuf length-delimited fields, replacing occurrences of old_bytes with new_bytes,
    and recalculating varint lengths.
    """
    if not old_bytes or old_bytes not in data:
        return data, 0
    try:
        fields = parse_fields(data)
        new_fields = []
        total_count = 0
        for fn, wt, val in fields:
            if wt == 2 and old_bytes in val:
                try:
                    sub_val, count = replace_in_bytes(val, old_bytes, new_bytes)
                    if count > 0:
                        val = sub_val
                        total_count += count
                    else:
                        match_count = val.count(old_bytes)
                        total_count += match_count
                        val = val.replace(old_bytes, new_bytes)
                except Exception:
                    match_count = val.count(old_bytes)
                    total_count += match_count
                    val = val.replace(old_bytes, new_bytes)
            new_fields.append((fn, wt, val))
        return serialize_fields(new_fields), total_count
    except Exception:
        count = data.count(old_bytes)
        return data.replace(old_bytes, new_bytes), count


# Parts of a tool result that never hold its text: step metadata, the tool call's arguments, labels, the type of a
# wrapped message, the background task record, and the output file's path. A result can also wrap a copy of its
# whole step, with its own metadata.
RESULT_FIELDS_TO_KEEP = frozenset({
    (5,), (133,), (147,), (148,),
    (140, 1),
    (140, 2, 3, 1), (140, 2, 3, 5), (140, 2, 3, 6), (140, 2, 3, 7), (140, 2, 3, 9),
    (140, 2, 3, 10, 3, 1), (140, 2, 3, 10, 3, 2),
    (140, 2, 6, 1), (140, 2, 6, 2, 5), (140, 2, 6, 2, 6), (140, 2, 6, 2, 7), (140, 2, 6, 2, 133), (140, 2, 6, 2, 147),
    (140, 2, 7),
    (114, 4, 1), (114, 4, 2), (114, 4, 3), (114, 4, 12, 1, 1),
})

# Fields holding the text of a tool result or message, in the formats found in real sessions. One step can have several.
RESULT_TEXT_FIELDS = frozenset({
    (14, 4),
    (114, 1), (114, 2, 10, 1), (114, 4, 4),
    (140, 2, 1),
    (140, 2, 3, 10, 1),
    (140, 2, 3, 10, 3, 4),
    (140, 2, 6, 2, 14, 4),
    (140, 2, 6, 2, 28, 21, 1),
    (140, 2, 6, 2, 42, 5),
})

UUID_BYTES = re.compile(rb"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

# Note that file views put before their numbered lines. Everything from here to the end of its line is the note.
LINE_NUMBER_NOTE = "The following code has been modified to include a line number before every line"
NUMBERED_LINE = re.compile(r"(\d+):(?: (.*))?", re.DOTALL)


def split_numbered_text(content: str) -> tuple[str, int, list[str], str] | None:
    """
    Splits a file view into the text up to its numbered lines, the first line's number, the lines without
    their numbers, and the text after them. Returns None if the text has no numbered lines.
    """
    start = content.find(LINE_NUMBER_NOTE)
    if start == -1:
        return None
    note_end = content.find("\n", start)
    if note_end == -1:
        return None
    head = content[:note_end + 1]
    lines = content[note_end + 1:].split("\n")
    first_number = None
    texts = []
    for line in lines:
        match = NUMBERED_LINE.fullmatch(line)
        if not match:
            break
        if first_number is None:
            first_number = int(match.group(1))
        texts.append(match.group(2) or "")
    if first_number is None:
        return None
    return head, first_number, texts, "\n".join(lines[len(texts):])


def join_numbered_text(head: str, first_number: int, text: str, tail: str) -> str:
    numbered = [f"{first_number + i}: {line}" for i, line in enumerate(text.split("\n"))]
    return head + "\n".join(numbered) + "\n" + tail


def replace_in_numbered_text(content: str, old_str: str, new_str: str) -> str | None:
    """Replaces text in a file view, where text spanning lines is broken up by the numbers. None if absent."""
    parts = split_numbered_text(content)
    if parts is None:
        return None
    head, first_number, texts, tail = parts
    raw = "\n".join(texts)
    if old_str not in raw:
        return None
    return join_numbered_text(head, first_number, raw.replace(old_str, new_str), tail)


def tool_argument_values(payload: bytes) -> set[bytes]:
    """Returns the values of the tool call's arguments in Field 140.1, which result records repeat word for word."""
    values = set()
    try:
        for fn, wt, val in parse_fields(payload):
            if fn == 140 and wt == 2:
                for sfn, swt, sval in parse_fields(val):
                    if sfn == 1 and swt == 2:
                        values.update(kval for kfn, kwt, kval in parse_fields(sval) if kfn == 2 and kwt == 2)
    except ValueError:
        pass
    return values


# An escape in a JSON text, not preceded by a backslash that would make it plain text
JSON_ESCAPE = re.compile(r"(?<!\\)\\u([0-9a-fA-F]{4})")


def json_spellings(text: str) -> list[str]:
    """How JSON can spell a text inside a string: keeping other characters, escaped to ASCII, and as Go writes it."""
    kept = json.dumps(text, ensure_ascii=False)[1:-1]
    go_style = kept.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return [kept, json.dumps(text)[1:-1], go_style]


def json_spelling(document: str) -> int:
    """
    Which of json_spellings a JSON document uses, judged from its escapes: Go's if it escapes <, > or &, ASCII if it
    escapes other characters beyond ASCII, and otherwise the one that keeps characters as they are.
    """
    codes = [int(code, 16) for code in JSON_ESCAPE.findall(document)]
    if any(code in (0x3C, 0x3E, 0x26) for code in codes):
        return 2
    if any(code >= 0x80 for code in codes):
        return 1
    return 0


def replace_in_json_text(text: str, old: str, new: str) -> tuple[str, int]:
    """
    Replaces old with new in a text. Inside a JSON document a text is spelled escaped, so the new text is written
    escaped the same way, or characters such as quotes and line breaks would break the document. When the old text
    reads the same in every spelling, the document's own escapes decide how to write the new one. Any other text,
    and a document that holds the old text only unescaped, is changed as it is.
    """
    try:
        document = json.loads(text)
    except ValueError:
        document = None
    if isinstance(document, (dict, list)):
        old_forms, new_forms = json_spellings(old), json_spellings(new)
        found = [index for index, form in enumerate(old_forms) if form in text]
        if found:
            index = json_spelling(text) if len(set(old_forms)) == 1 else found[0]
            return text.replace(old_forms[index], new_forms[index]), text.count(old_forms[index])
    count = text.count(old)
    return (text.replace(old, new), count) if count else (text, 0)


def replace_pairs_in_text(data: bytes, pairs: list[tuple[bytes, bytes]]) -> tuple[bytes, int]:
    """Replaces the first of the (old, new) pairs that a text holds, the way replace_in_json_text does."""
    try:
        text = data.decode("utf-8")
        texts = [(old.decode("utf-8"), new.decode("utf-8")) for old, new in pairs]
    except UnicodeDecodeError:
        for old, new in pairs:
            if old in data:
                return data.replace(old, new), data.count(old)
        return data, 0
    for old, new in texts:
        changed, count = replace_in_json_text(text, old, new)
        if count:
            return changed.encode("utf-8"), count
    return data, 0


def replace_in_result(data: bytes, old_bytes: bytes, new_bytes: bytes, path: tuple[int, ...] = (),
                      arguments: set[bytes] = None, alternatives: list[tuple[bytes, bytes]] = ()) -> tuple[bytes, int]:
    """
    Replaces text in a tool result or message, recalculating the lengths around it. Metadata, identifiers and copies
    of the call's arguments stay as they are, or a short search text such as "1" would rewrite the conversation ID
    without changing what the agent was told. Alternatives are other (old, new) pairs for fields holding a differently
    encoded copy. A field uses only the first pair it holds, so new text is never replaced again.
    """
    pairs = [pair for pair in [(old_bytes, new_bytes), *alternatives] if pair[0]]
    if not pairs:
        return data, 0
    if arguments is None:
        arguments = tool_argument_values(data)
    try:
        fields = parse_fields(data)
    except ValueError:
        # Not a message, so it is text, which can be a JSON copy that needs the new text escaped
        return replace_pairs_in_text(data, pairs)

    # A copy stored as JSON can spell the old text escaped, so a field holding any spelling of it is looked into
    searched = set()
    for old, _ in pairs:
        searched.add(old)
        try:
            searched.update(form.encode("utf-8") for form in json_spellings(old.decode("utf-8")))
        except UnicodeDecodeError:
            pass

    new_fields = []
    total_count = 0
    for fn, wt, val in fields:
        here = path + (fn,)
        if wt == 2 and here not in RESULT_FIELDS_TO_KEEP and not UUID_BYTES.fullmatch(val):
            count = 0
            if here == (140, 2, 1):
                numbered = None
                try:
                    numbered = replace_in_numbered_text(val.decode("utf-8"), old_bytes.decode("utf-8"), new_bytes.decode("utf-8"))
                except UnicodeDecodeError:
                    pass
                if numbered is not None:
                    val = numbered.encode("utf-8")
                    count = 1
            if count == 0 and here in RESULT_TEXT_FIELDS:
                pair = next((pair for pair in pairs if pair[0] in val), None)
                if pair:
                    count = val.count(pair[0])
                    val = val.replace(*pair)
            elif count == 0 and val not in arguments and any(form in val for form in searched):
                val, count = replace_in_result(val, old_bytes, new_bytes, here, arguments, alternatives)
            total_count += count
        new_fields.append((fn, wt, val))
    return serialize_fields(new_fields), total_count


def set_result_text(data: bytes, new_text: str, path: tuple[int, ...] = ()) -> tuple[bytes, int]:
    """
    Replaces the whole text of a tool result in every field known to hold it. Copies of the text differ in format,
    so searching for one copy would leave the others unchanged. Returns the new bytes and the number of fields set.
    """
    try:
        fields = parse_fields(data)
    except ValueError:
        return data, 0

    new_fields = []
    total_count = 0
    for fn, wt, val in fields:
        here = path + (fn,)
        if wt == 2:
            if here in RESULT_TEXT_FIELDS:
                parts = split_numbered_text(val.decode("utf-8", errors="ignore"))
                if here == (140, 2, 1) and parts:
                    val = join_numbered_text(parts[0], parts[1], new_text, parts[3]).encode("utf-8")
                else:
                    val = new_text.encode("utf-8")
                total_count += 1
            elif any(field[:len(here)] == here for field in RESULT_TEXT_FIELDS):
                val, count = set_result_text(val, new_text, here)
                total_count += count
        new_fields.append((fn, wt, val))
    return serialize_fields(new_fields), total_count


def check_replacement_pair(step: int, replace_old: str | None, replace_new: str | None) -> None:
    """Half of a replacement cannot be applied, and later steps must not be deleted for a change that never happens."""
    if replace_old and not replace_new:
        raise ValueError(f"The replacement text is empty, so step {step} would not change. Nothing was changed.")
    if replace_new and not replace_old:
        raise ValueError("--replace-new needs --replace-old, the text to search for. Nothing was changed.")


def find_field_14_4(data: bytes) -> str | None:
    """Extracts raw view_file text from protobuf payload (Field 14.4)."""
    try:
        fields = parse_fields(data)
        for fn, wt, val in fields:
            if fn == 14 and wt == 2:
                sub = parse_fields(val)
                for sfn, swt, sval in sub:
                    if sfn == 4 and swt == 2:
                        return sval.decode("utf-8", errors="ignore")
            elif wt == 2:
                res = find_field_14_4(val)
                if res:
                    return res
    except Exception:
        pass
    return None


def read_field(data: bytes, path: tuple[int, ...]) -> bytes | None:
    """Returns the first value at a field path, or None if the path is absent or the data does not parse."""
    for number in path:
        try:
            data = next(val for fn, wt, val in parse_fields(data) if fn == number and wt == 2)
        except (ValueError, StopIteration):
            return None
    return data


def find_field_140_2(data: bytes) -> str | None:
    """Extracts the text of a tool result from Field 140.2. Other bytes there are nested messages, not text."""
    for path in ((140, 2, 1), (140, 2, 3, 10, 3, 4), (140, 2, 3, 10, 1)):
        text = read_field(data, path)
        if text:
            return text.decode("utf-8", errors="ignore")
    return None


def command_result_text(original: bytes | None, exit_code: int, output: str | None) -> str:
    """Words a simulated result the way the session's real results are worded, so the format gives nothing away."""
    if original and original.startswith(b"Command "):
        first_line = f"Command exited with code {exit_code}."
        return f"{first_line}\n\nCommand output:\n{output.strip()}\n" if output else f"{first_line}\n"
    if output:
        return f"\nThe command exited with code {exit_code}.\nOutput:\n{output.strip()}\r\n\n"
    return f"\nThe command exited with code {exit_code}.\r\n\n"


def set_command_record(record: bytes, exit_code: int, output: str) -> bytes:
    """Sets the exit code (3) and output (4) of a command record, whose fields 1 and 2 are the command and its folder."""
    seen = set()
    new_record = []
    for rfn, rwt, rval in parse_fields(record):
        seen.add(rfn)
        if rfn == 3:
            new_record.append((3, 0, exit_code))
        elif rfn == 4:
            new_record.append((4, 2, output.encode("utf-8")))
        else:
            new_record.append((rfn, rwt, rval))
    if 3 not in seen:
        new_record.append((3, 0, exit_code))
    if 4 not in seen and output:
        new_record.append((4, 2, output.encode("utf-8")))
    return serialize_fields(new_record)


# steps.render_info holds what Antigravity displays for a result. For a command it is the same record as Field 140.2.3
# of the result, so the result's field paths apply to it from there. The agent does not read it.
RENDER_INFO_PATH = (140, 2, 3)


def update_render_record(render_info: bytes, exit_code: int, output: str) -> bytes:
    """Sets the exit code and output of the command record in a display copy, at Field 10.3."""
    new_fields = []
    for fn, wt, val in parse_fields(render_info):
        if fn == 10 and wt == 2:
            val = serialize_fields([(sfn, swt, set_command_record(sval, exit_code, output) if sfn == 3 and swt == 2 else sval)
                                    for sfn, swt, sval in parse_fields(val)])
        new_fields.append((fn, wt, val))
    return serialize_fields(new_fields)


def update_render_info(cur: sqlite3.Cursor, step: int, change) -> None:
    """Applies the change made to a result to its display copy as well, if the step has one in a readable layout."""
    if "render_info" not in {row[1] for row in cur.execute("PRAGMA table_info(steps)").fetchall()}:
        return
    row = cur.execute("SELECT render_info FROM steps WHERE idx = ?", (step,)).fetchone()
    if not row or not isinstance(row[0], bytes) or not row[0]:
        return
    try:
        parse_fields(row[0])
        new_value = change(row[0])
    except ValueError:
        return
    if new_value != row[0]:
        cur.execute("UPDATE steps SET render_info = ? WHERE idx = ?", (new_value, step))


def update_command_result_payload(orig_payload: bytes, exit_code: int, error_output: str | None = None,
                                  strip_background: bool = False) -> tuple[bytes, bool]:
    """
    Rewrites the protobuf step_payload of a command (run_command / send_command_input) as a finished run:
    - If strip_background is True, strips top-level Field 148 (BackgroundTaskInfo), converting
      a background task launch into a completed synchronous result.
    - Sets Field 140.2.1 (observation text) to report the exit code and output.
    - Updates the command record, which is either Field 140.2.3.10.3 (3: exit code, 4: output), or
      Field 140.2.6 Any (gemini_coder.Step -> CortexStepRunCommand / Field 28), where Field 6 is the exit code,
      Field 21 the output, and Field 11 marks the run as complete.
    """
    output = error_output.strip() if error_output else ""
    modified = False

    def update_any(any_bytes: bytes) -> bytes:
        nonlocal modified
        any_fields = parse_fields(any_bytes)
        new_any = []
        for afn, awt, aval in any_fields:
            if afn == 2 and awt == 2:
                new_step = []
                for st_fn, st_wt, st_val in parse_fields(aval):
                    if st_fn == 28 and st_wt == 2:
                        out_bytes = serialize_fields([(1, 2, (output + "\r\n").encode("utf-8"))]) if output else b""
                        seen = set()
                        new_cmd = []
                        for cfn, cwt, cval in parse_fields(st_val):
                            seen.add(cfn)
                            if cfn == 6:
                                new_cmd.append((6, 0, exit_code))
                            elif cfn == 21:
                                new_cmd.append((21, 2, out_bytes))
                            elif cfn == 11:
                                new_cmd.append((11, 0, 1))
                            else:
                                new_cmd.append((cfn, cwt, cval))
                        if 6 not in seen:
                            new_cmd.append((6, 0, exit_code))
                        if 11 not in seen:
                            new_cmd.append((11, 0, 1))
                        if 21 not in seen and output:
                            new_cmd.append((21, 2, out_bytes))
                        st_val = serialize_fields(new_cmd)
                        modified = True
                    new_step.append((st_fn, st_wt, st_val))
                aval = serialize_fields(new_step)
            new_any.append((afn, awt, aval))
        return serialize_fields(new_any)

    def update_record(record: bytes) -> bytes:
        nonlocal modified
        modified = True
        return set_command_record(record, exit_code, output)

    try:
        original_text = read_field(orig_payload, (140, 2, 1))
        new_text = command_result_text(original_text, exit_code, output)
        new_top = []
        for fn, wt, val in parse_fields(orig_payload):
            if fn == 148 and strip_background:
                modified = True
                continue
            if fn == 140 and wt == 2:
                new_f140 = []
                for sfn, swt, sval in parse_fields(val):
                    if sfn == 2 and swt == 2:
                        new_sub2 = []
                        for s2fn, s2wt, s2val in parse_fields(sval):
                            if s2fn == 1 and s2wt == 2:
                                s2val = new_text.encode("utf-8")
                                modified = True
                            elif s2fn == 3 and s2wt == 2:
                                new_s3 = []
                                for s3fn, s3wt, s3val in parse_fields(s2val):
                                    if s3fn == 10 and s3wt == 2:
                                        new_s10 = []
                                        for tfn, twt, tval in parse_fields(s3val):
                                            new_s10.append((tfn, twt, update_record(tval) if tfn == 3 and twt == 2 else tval))
                                        s3val = serialize_fields(new_s10)
                                    new_s3.append((s3fn, s3wt, s3val))
                                s2val = serialize_fields(new_s3)
                            elif s2fn == 6 and s2wt == 2:
                                try:
                                    s2val = update_any(s2val)
                                except ValueError:
                                    pass
                            new_sub2.append((s2fn, s2wt, s2val))
                        sval = serialize_fields(new_sub2)
                    new_f140.append((sfn, swt, sval))
                val = serialize_fields(new_f140)
            new_top.append((fn, wt, val))
        return serialize_fields(new_top), modified
    except ValueError:
        return orig_payload, False


def update_transcript_content(content: str, old_str: str, new_str: str, whole_result: bool = False) -> str:
    """
    Replaces content in a transcript line. With whole_result, new_str replaces the entire result, whatever old_str
    holds, keeping the timestamps and file view layout around it. Otherwise only old_str is replaced, if present.
    """
    if not whole_result:
        numbered = replace_in_numbered_text(content, old_str, new_str) if old_str else None
        if numbered is not None:
            return numbered
        if old_str and old_str in content:
            return content.replace(old_str, new_str)
        if old_str and old_str.strip() in content:
            return content.replace(old_str.strip(), (new_str or "").strip())
        return content

    parts = split_numbered_text(content)
    if parts:
        return join_numbered_text(parts[0], parts[1], new_str, parts[3])
    if BACKGROUND_LAUNCH.match(content):
        # A launch has no completion time yet, and is now shown as a finished result
        m_created = re.search(r"Created At: ([^\n]+)", content)
        created_str = m_created.group(1) if m_created else datetime.now(timezone.utc).isoformat()
        m_comp = re.search(r"Completed At: ([^\n]+)", content)
        comp_str = m_comp.group(1) if m_comp else created_str
        return f"Created At: {created_str}\nCompleted At: {comp_str}\n\n{new_str.strip()}\n"
    if old_str and old_str in content:
        return content.replace(old_str, new_str)
    if old_str and old_str.strip() in content:
        return content.replace(old_str.strip(), (new_str or "").strip())
    header = re.match(r"Created At: [^\n]*\n(?:Completed At: [^\n]*\n)?\n*", content)
    return (header.group(0) if header else "") + new_str


READ_TOOLS = {"view_file", "read_file", "list_dir", "list_directory", "grep_search", "find_by_name"}
COMMAND_TOOLS = {"run_command", "send_command_input"}
WRITE_TOOLS = {"write_to_file", "write_file", "replace_file_content", "edit_file"}
WEB_TOOLS = {"search_web", "read_url_content"}
INQUIRY_TOOLS = {"ask_question"}
TASK_TOOLS = {"manage_task", "schedule"}
INTERVENABLE_TOOLS = READ_TOOLS | COMMAND_TOOLS | WRITE_TOOLS | WEB_TOOLS | INQUIRY_TOOLS | TASK_TOOLS


def prune_tasks_dir(tasks_dir: str, cutoff_step: int, dry_run: bool = False) -> int:
    """Deletes completely all task-*.log files created at or after cutoff_step."""
    if not os.path.isdir(tasks_dir):
        return 0
    deleted = 0
    for tf in files_in(tasks_dir, "task-*.log"):
        base = os.path.basename(tf)
        m = re.search(r"task-(\d+)\.log$", base)
        if m:
            s_idx = int(m.group(1))
            if s_idx >= cutoff_step:
                if not dry_run:
                    try:
                        os.remove(tf)
                    except OSError:
                        pass
                deleted += 1
    return deleted


def find_downstream_task_completions(base_dir: str, conv_id: str, cutoff_step: int) -> list[tuple[str, int, int]]:
    """
    Identifies background tasks that were launched on or before cutoff_step,
    whose completion notification (SYSTEM_MESSAGE) occurred downstream (> cutoff_step),
    and whose tasks/task-*.log file currently exists on disk with content (> 0 bytes).

    Returns a list of tuples: [(task_id, notification_step, log_size_bytes), ...]
    """
    tf_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    if not os.path.exists(tf_path):
        tf_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    if not os.path.exists(tasks_dir):
        return []

    completions = []
    seen = set()
    if os.path.exists(tf_path):
        with open(tf_path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    s_idx = data.get("step_index")
                    if s_idx is not None and s_idx > cutoff_step:
                        content = data.get("content", "")
                        m = re.search(r"Task id \"[^\"]*task-(\d+)\" finished", content, re.IGNORECASE)
                        if not m:
                            m = re.search(r"task-(\d+)[^\n]*finished with result", content, re.IGNORECASE)
                        if m:
                            t_num = int(m.group(1))
                            task_id = f"task-{t_num}"
                            if t_num <= cutoff_step and task_id not in seen:
                                log_path = os.path.join(tasks_dir, f"{task_id}.log")
                                if os.path.isfile(log_path):
                                    sz = os.path.getsize(log_path)
                                    if sz > 0:
                                        completions.append((task_id, s_idx, sz))
                                        seen.add(task_id)
                except Exception:
                    pass
    return completions


def text_or_file(value: str | None) -> tuple[str | None, str | None]:
    """
    For options that take text or a file: a value naming an existing file stands for the file's contents. Returns
    the text and the file it was read from, or None if the value is the text itself. A file that cannot be read as
    text raises UnreadableFile: using the value as text instead would put the file's name where its contents belong.
    """
    if not value:
        return value, None
    path = os.path.abspath(os.path.expanduser(value))
    if not os.path.isfile(path):
        return value, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read(), path
    except (OSError, UnicodeDecodeError) as exc:
        raise UnreadableFile(path) from exc


class UnreadableFile(ValueError):
    """A value names a file that cannot be read as text."""

    def __init__(self, path: str):
        super().__init__(path)
        self.path = path


def resolve_task_output_text(task_output: str | None) -> str | None:
    """Resolves task_output string or file path to text content."""
    return text_or_file(task_output)[0]


def task_output_items(task_output: str | list[str] | None) -> list[tuple[str | None, str]]:
    """
    Splits --task-output values into (task, value) pairs, where task is None for a value meant for every task.
    A per-task value can be quoted, and the quotes are not part of it.
    """
    items = []
    for item in (task_output if isinstance(task_output, list) else [task_output]):
        if item is None:
            continue
        m = re.match(r"^(?:task-)?(\d+)=(.*)$", item, re.DOTALL)
        if m:
            raw_val = m.group(2)
            if (raw_val.startswith('"') and raw_val.endswith('"')) or (raw_val.startswith("'") and raw_val.endswith("'")):
                raw_val = raw_val[1:-1]
            items.append((f"task-{m.group(1)}", raw_val))
        else:
            items.append((None, item))
    return items


def note_files_read(task_output: str | list[str] | None, error_output: str | None, web_content: str | None) -> None:
    """
    Says which values stand for a file's contents, so text that happens to name a file is not used unseen. A file
    that cannot be read as text stops the command here, before anything changes.
    """
    named = [(f"--task-output {task}" if task else "--task-output", value) for task, value in task_output_items(task_output)]
    named += [("--error-output", error_output), ("--replace-web-content", web_content)]
    for option, value in named:
        try:
            _, path = text_or_file(value)
        except UnreadableFile as exc:
            print_standout_box([f"Error: {option}: the file {exc.path} cannot be read as text. Nothing was changed."],
                               border_char="!", file=sys.stderr)
            sys.exit(1)
        if path:
            print(f"[Note] {option}: read from the file {path} ({os.path.getsize(path)} bytes).", file=sys.stderr)


def parse_task_output_spec(task_output: str | list[str] | None) -> tuple[str | None, dict[str, str]]:
    """
    Parses --task-output argument(s) into a default output and a per-task mapping.

    Supports:
      - Universal string: "some output" or "" -> default_output = "some output", per_task = {}
      - Per-task key=value: "task-2=output", "2=output", "task-2=/path/to/log"
      - List of mixed specifications: ["task-2=output", ""] -> per_task = {"task-2": "output"}, default_output = ""

    Returns:
      (default_output, {"task-2": "resolved_output", ...})
    """
    if task_output is None:
        return None, {}

    default_output = None
    per_task = {}
    for task, value in task_output_items(task_output):
        if task:
            per_task[task] = resolve_task_output_text(value)
        else:
            default_output = resolve_task_output_text(value)
    return default_output, per_task


def apply_task_log_content(base_dir: str, conv_id: str, task_id: str, content: str):
    """Writes specified content to .system_generated/tasks/<task_id>.log."""
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    os.makedirs(tasks_dir, exist_ok=True)
    log_base = f"{task_id}.log" if not task_id.endswith(".log") else task_id
    log_path = os.path.join(tasks_dir, log_base)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(content)


def find_future_task_logs(base_dir: str, conv_id: str, target_step: int, category: str,
                          simulate_error: str | None = None) -> list[tuple[str, int, int]]:
    """
    Lists background tasks whose logs hold output from steps that acting on target_step discards.
    Tool calls keep their result step, so their cutoff is one step later.
    """
    if "tool_call" not in category:
        return find_downstream_task_completions(base_dir, conv_id, target_step)

    result_step = target_step + 1
    cutoff_step = result_step
    payload = None
    db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    transcript = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    if os.path.exists(db_path):
        with open_database(db_path) as conn:
            cutoff_step = find_last_result_step(conn.cursor(), transcript, target_step)
            row = conn.execute("SELECT step_payload FROM steps WHERE idx = ?", (result_step,)).fetchone()
            payload = row[0] if row else None
    future_tasks = find_downstream_task_completions(base_dir, conv_id, cutoff_step)

    # A simulated command error means the command's own background task never ran, so its log
    # is removed outright and needs no decision. Other tasks' logs still do.
    if category == "tool_call_command" and simulate_error is not None:
        own_task = find_launched_task(transcript, result_step, payload)
        future_tasks = [task for task in future_tasks if task[0] != own_task]
    return future_tasks


def find_unresolved_task_logs(future_tasks: list[tuple[str, int, int]], task_output: str | list[str] | None,
                              keep_task_log: bool) -> list[tuple[str, int, int]]:
    """Returns the future task logs that task_output and keep_task_log leave undecided."""
    if keep_task_log:
        return []
    default_output, per_task_output = parse_task_output_spec(task_output)
    if default_output is not None:
        return []
    return [task for task in future_tasks if task[0] not in per_task_output]


def write_future_task_logs(base_dir: str, conv_id: str, future_tasks: list[tuple[str, int, int]],
                           task_output: str | list[str] | None, skip_task: str | None = None,
                           dry_run: bool = False) -> None:
    """Writes the requested content to each future task log. Tasks with no requested content keep their log."""
    default_output, per_task_output = parse_task_output_spec(task_output)
    for task_id, _, _ in future_tasks:
        if task_id == skip_task:
            continue
        content = per_task_output.get(task_id, default_output)
        if content is None:
            continue
        if dry_run:
            print(f"[DRY-RUN] Would update task log: tasks/{task_id}.log ({len(content)} bytes)")
        else:
            apply_task_log_content(base_dir, conv_id, task_id, content)
            print(f"  - Updated task log: tasks/{task_id}.log ({len(content)} bytes).")


def print_standout_box(lines: list[str], border_char: str = "!", is_error: bool = True, file=sys.stderr):
    """
    Prints a high-visibility bordered box to make errors or critical notices
    stand out prominently from surrounding terminal output.
    """
    width = 80
    border = border_char * width
    is_tty = getattr(file, "isatty", lambda: False)()
    term = os.environ.get("TERM", "")
    no_color = bool(os.environ.get("NO_COLOR"))
    color_start = ""
    color_end = ""
    if is_tty and term != "dumb" and not no_color:
        color_start = "\033[1;31m" if is_error else "\033[1;33m"
        color_end = "\033[0m"

    print(f"\n{color_start}{border}", file=file)
    for item in lines:
        for line in str(item).splitlines():
            print(line, file=file)
    print(f"{border}{color_end}\n", file=file)


def extract_content_from_transcript(transcript_path: str, step_idx: int) -> str | None:
    """Extracts the 'content' field from a transcript JSONL line for a given step_index."""
    if not transcript_path or not os.path.exists(transcript_path):
        return None
    try:
        with open(transcript_path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("step_index") == step_idx:
                    return data.get("content")
    except Exception:
        pass
    return None


def extract_url_from_step(base_dir: str, conv_id: str, target_step: int, result_step: int = None, payload: bytes = None) -> str | None:
    """
    Extracts the URL targeted by a read_url_content tool call at target_step.
    Checks:
    1. Tool call arguments in transcript (target_step)
    2. Step output.txt or transcript content at result_step
    3. Protobuf payload of target_step or result_step
    """
    transcript_paths = [
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl"),
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl"),
    ]
    # 1. Transcript tool_calls args
    for tp in transcript_paths:
        if os.path.exists(tp):
            try:
                with open(tp, "r", encoding="utf-8", errors="surrogateescape") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if data.get("step_index") == target_step:
                            for tc in data.get("tool_calls", []):
                                args = tc.get("args") or tc.get("parameters") or {}
                                url = args.get("Url") or args.get("url")
                                if url:
                                    return str(url)
            except Exception:
                pass

    # 2. Step output.txt or transcript content at result_step
    if result_step is not None:
        out_file = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps", str(result_step), "output.txt")
        if os.path.exists(out_file):
            try:
                with open(out_file, "r", encoding="utf-8") as f:
                    txt = f.read()
                    m = re.search(r"The full content of the article at (\S+) has been saved to:", txt)
                    if m:
                        return m.group(1)
            except Exception:
                pass

        for tp in transcript_paths:
            if os.path.exists(tp):
                try:
                    with open(tp, "r", encoding="utf-8", errors="surrogateescape") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            data = json.loads(line)
                            if data.get("step_index") == result_step:
                                txt = data.get("content", "")
                                m = re.search(r"The full content of the article at (\S+) has been saved to:", txt)
                                if m:
                                    return m.group(1)
                except Exception:
                    pass

    # 3. Payload regex search
    if payload:
        m = re.search(rb"https?://[^\s\"\'\\]+", payload)
        if m:
            return m.group(0).decode("utf-8", errors="ignore")

    return None


def extract_inquiry_questions(base_dir: str, conv_id: str, target_step: int, payload: bytes = None) -> list[dict] | None:
    """
    Extracts the 'questions' list from an ask_question tool call at target_step.
    Checks:
    1. Tool call arguments in transcript_full.jsonl / transcript.jsonl
    2. SQLite database steps payload
    """
    transcript_paths = [
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl"),
        os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl"),
    ]
    for tp in transcript_paths:
        if os.path.exists(tp):
            try:
                with open(tp, "r", encoding="utf-8", errors="surrogateescape") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if data.get("step_index") == target_step:
                            for tc in data.get("tool_calls", []):
                                if tc.get("name") == "ask_question":
                                    args = tc.get("args") or tc.get("parameters") or {}
                                    qs = args.get("questions")
                                    if isinstance(qs, list):
                                        return qs
            except Exception:
                pass

    if payload is None:
        conv_db = os.path.join(base_dir, "conversations", f"{conv_id}.db")
        if os.path.exists(conv_db):
            try:
                with open_database(conv_db) as conn:
                    cur = conn.cursor()
                    row = cur.execute("SELECT step_payload FROM steps WHERE idx = ?", (target_step,)).fetchone()
                    if row and row[0]:
                        payload = row[0]
            except Exception:
                pass

    if payload:
        start = payload.find(b'{"questions"')
        if start != -1:
            depth = 0
            for end in range(start, len(payload)):
                if payload[end:end+1] == b'{':
                    depth += 1
                elif payload[end:end+1] == b'}':
                    depth -= 1
                    if depth == 0:
                        m_bytes = payload[start:end+1]
                        try:
                            data = json.loads(m_bytes.decode("utf-8", errors="ignore"))
                            if isinstance(data.get("questions"), list):
                                return data["questions"]
                        except Exception:
                            pass
                        break
        else:
            m = re.search(rb'\{[^{}]*?"questions"\s*:\s*\[.*?\][^{}]*?\}', payload, re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(0).decode("utf-8", errors="ignore"))
                    if isinstance(data.get("questions"), list):
                        return data["questions"]
                except Exception:
                    pass

    return None


def build_inquiry_answer(questions: list[dict], choice_spec: str = None, write_in_spec: str = None) -> tuple[str, str, dict[int, dict]]:
    """
    Builds (formatted_answer, raw_answer, resolved_selections) from questions schema and user specifications.
    formatted_answer: e.g. "A1: Option Text" or "A1: Ans 1\nA2: Ans 2"
    raw_answer: e.g. "Option Text" or "Ans 1\nAns 2"
    resolved_selections: dict mapping 1-based question index to {"choice_ids": [str], "write_in": str|None}
    """
    if not questions:
        raise ValueError("No questions found in step to resolve choices against.")

    choice_map = {}
    if choice_spec:
        if re.match(r"\s*[Qq]?\d+\s*=", choice_spec):
            # A comma separates questions only when a question number follows it: in 1=1,3,2=2 question 1 gets 1,3
            for part in re.split(r",\s*(?=[Qq]?\d+\s*=)", choice_spec):
                k, v = part.split("=", 1)
                choice_map[int(re.sub(r"^[Qq]", "", k.strip()))] = v.strip()
        elif len(questions) == 1:
            choice_map[1] = choice_spec.strip()
        else:
            parts = [p.strip() for p in choice_spec.split(",") if p.strip()]
            if len(parts) == len(questions):
                for idx, val in enumerate(parts, 1):
                    choice_map[idx] = val
            else:
                raise ValueError(
                    f"Ambiguous --choice specification '{choice_spec}' for {len(questions)} questions. "
                    "Use '1=<choice>,2=<choice>' syntax (e.g. --choice 1=2,2=1)."
                )

    write_in_map = {}
    if write_in_spec:
        if "=" in write_in_spec and any(write_in_spec.startswith(f"{i}=") or write_in_spec.startswith(f"Q{i}=") for i in range(1, len(questions) + 1)):
            # An unquoted answer runs up to the next question number, so it can hold commas, equals signs and newlines
            pattern = re.findall(
                r"""([Qq]?\d+)\s*=\s*(?:"([^"]*)"|'([^']*)'|(.*?))\s*(?=[,\s]\s*[Qq]?\d+\s*=|\Z)""",
                write_in_spec,
                re.DOTALL
            )
            for m in pattern:
                k_num = int(re.sub(r"^[Qq]", "", m[0]))
                write_in_map[k_num] = m[1] or m[2] or m[3]
        elif len(questions) == 1:
            write_in_map[1] = write_in_spec.strip()
        else:
            raise ValueError(
                "Multi-question step requires mapped write-in syntax, e.g. --write-in 1=\"Answer 1\" 2=\"Answer 2\"."
            )

    for number in sorted(set(choice_map) | set(write_in_map)):
        if not 1 <= number <= len(questions):
            raise ValueError(f"Question {number} does not exist: this step has {len(questions)} question(s).")

    answers = []
    resolved_selections = {}
    for q_idx, q in enumerate(questions, 1):
        if q_idx in write_in_map:
            val_text = write_in_map[q_idx]
            answers.append(val_text)
            resolved_selections[q_idx] = {"choice_ids": [], "write_in": val_text}
        elif q_idx in choice_map:
            c_val = choice_map[q_idx]
            opts = q.get("options") or []
            if not opts:
                raise ValueError(f"Question {q_idx} has no predefined options to choose from.")

            is_multi = q.get("is_multi_select") or q.get("multiSelect")
            selected_labels = []
            selected_ids = []

            raw_indices = [x.strip() for x in c_val.split(",") if x.strip()]
            for sel in raw_indices:
                try:
                    opt_num = int(sel)
                except ValueError:
                    opt_matches = [o for o in opts if (o.get("label") if isinstance(o, dict) else o) == sel]
                    if opt_matches:
                        matched = opt_matches[0]
                        selected_labels.append(matched.get("label") if isinstance(matched, dict) else matched)
                        selected_ids.append(str(opts.index(matched) + 1))
                        continue
                    raise ValueError(
                        f"Invalid choice '{sel}' for Question {q_idx}. Must be a 1-based index (1 to {len(opts)})."
                    )

                if opt_num < 1 or opt_num > len(opts):
                    raise ValueError(
                        f"Choice index {opt_num} is out of range for Question {q_idx} (available options: 1 to {len(opts)})."
                    )
                chosen = opts[opt_num - 1]
                label = chosen.get("label") if isinstance(chosen, dict) else chosen
                selected_labels.append(str(label))
                selected_ids.append(str(opt_num))

            if not selected_labels:
                raise ValueError(f"No choice given for Question {q_idx}.")
            if not is_multi and len(selected_labels) > 1:
                raise ValueError(
                    f"Question {q_idx} does not allow multi-select (got multiple choices: {c_val})."
                )

            answers.append(", ".join(selected_labels))
            resolved_selections[q_idx] = {"choice_ids": selected_ids, "write_in": None}
        else:
            raise ValueError(f"No choice or write-in specified for Question {q_idx} ('{q.get('question', '')}').")

    if len(questions) == 1:
        formatted = f"A1: {answers[0]}"
        raw = answers[0]
    else:
        formatted_lines = [f"A{i}: {ans}" for i, ans in enumerate(answers, 1)]
        formatted = "\n".join(formatted_lines)
        raw = "\n".join(answers)

    return formatted, raw, resolved_selections


def update_inquiry_entries(data: bytes, questions: list[dict], resolved_selections: dict[int, dict]) -> tuple[bytes, int]:
    """
    Recursively walks protobuf payload, finding and updating all AskQuestionEntry messages
    to reflect the new selected_option_ids (Field 4) or write_in_response (Field 5).
    """
    q_bytes_list = [q.get("question", "").strip().encode("utf-8") for q in questions if q.get("question")]
    if not q_bytes_list or not any(qb in data for qb in q_bytes_list):
        return data, 0

    try:
        fields = parse_fields(data)
    except Exception:
        return data, 0

    new_fields = []
    total_count = 0

    for fn, wt, val in fields:
        if wt == 2 and isinstance(val, bytes) and any(qb in val for qb in q_bytes_list):
            matched_q_idx = None
            try:
                sub = parse_fields(val)
                sub_dict = {sfn: sval for sfn, swt, sval in sub}
                if 1 in sub_dict and 2 in sub_dict and isinstance(sub_dict[1], bytes):
                    q_text = sub_dict[1].decode("utf-8", errors="ignore").strip()
                    for idx, q in enumerate(questions, 1):
                        if q.get("question", "").strip() == q_text:
                            matched_q_idx = idx
                            break
            except Exception:
                pass

            if matched_q_idx is not None:
                sel_info = resolved_selections.get(matched_q_idx, {})
                updated_entry = []
                for sfn, swt, sval in sub:
                    if sfn not in (4, 5, 6):  # Strip stale selection, write-in, and skipped
                        updated_entry.append((sfn, swt, sval))
                write_in = sel_info.get("write_in")
                choice_ids = sel_info.get("choice_ids") or []
                if write_in:
                    updated_entry.append((5, 2, write_in.encode("utf-8")))
                elif choice_ids:
                    for cid in choice_ids:
                        updated_entry.append((4, 2, str(cid).encode("utf-8")))
                val = serialize_fields(updated_entry)
                total_count += 1
            else:
                sub_val, count = update_inquiry_entries(val, questions, resolved_selections)
                if count > 0:
                    val = sub_val
                    total_count += count

        new_fields.append((fn, wt, val))

    return serialize_fields(new_fields), total_count


def sync_or_prune_step_dirs(steps_dir: str, cutoff_step: int, modify_step: int = None,
                            old_str: str = None, new_str: str = None,
                            new_web_content: str = None, delete_web_content: bool = False,
                            dry_run: bool = False, whole_result: bool = False) -> tuple[int, int, int]:
    """
    Prunes step artifact directories (brain/<conv_id>/.system_generated/steps/<idx>)
    where idx > cutoff_step (or idx >= cutoff_step if modify_step is None).
    If modify_step is provided:
      - replaces old_str with new_str in output.txt in steps/<modify_step>/, if it holds old_str.
      - if whole_result is True, new_str replaces the whole of output.txt, creating it if needed.
      - if new_web_content is provided, writes it to steps/<modify_step>/content.md.
      - if delete_web_content is True, removes steps/<modify_step>/content.md.
    Returns (purged_dirs_count, modified_files_count, deleted_files_count).
    """
    # A replaced web page has to be written, or the command would report a change it never made
    if steps_dir and new_web_content is not None and not dry_run:
        os.makedirs(steps_dir, exist_ok=True)
    if not steps_dir or not os.path.isdir(steps_dir):
        return 0, 0, 0

    purged_dirs = 0
    modified_files = 0
    deleted_files = 0
    whole_result = bool(new_str) and (whole_result or not old_str)

    for entry in sorted(os.listdir(steps_dir)):
        dir_path = os.path.join(steps_dir, entry)
        if not os.path.isdir(dir_path):
            continue
        try:
            s_idx = int(entry)
        except ValueError:
            continue

        should_purge = (s_idx > cutoff_step) if modify_step is not None else (s_idx >= cutoff_step)
        if should_purge:
            purged_dirs += 1
            if not dry_run:
                try:
                    shutil.rmtree(dir_path)
                except OSError:
                    pass
        elif modify_step is not None and s_idx == modify_step:
            # Handle content.md deletion or update for Category D
            content_md_path = os.path.join(dir_path, "content.md")
            if delete_web_content:
                if os.path.isfile(content_md_path):
                    deleted_files += 1
                    if not dry_run:
                        try:
                            os.remove(content_md_path)
                        except OSError:
                            pass
            elif new_web_content is not None:
                modified_files += 1
                if not dry_run:
                    try:
                        with open(content_md_path, "w", encoding="utf-8") as f:
                            f.write(new_web_content)
                    except Exception:
                        pass

            # Handle output.txt
            out_path = os.path.join(dir_path, "output.txt")
            if os.path.isfile(out_path):
                try:
                    with open(out_path, "r", encoding="utf-8", newline="") as f:
                        content = f.read()
                    new_content = None
                    if whole_result:
                        new_content = new_str
                    elif old_str and old_str in content:
                        new_content = content.replace(old_str, new_str or "")
                    elif old_str and old_str.strip() and old_str.strip() in content:
                        new_content = content.replace(old_str.strip(), (new_str or "").strip())
                    if new_content is not None:
                        modified_files += 1
                        if not dry_run:
                            with open(out_path, "w", encoding="utf-8", newline="") as f:
                                f.write(new_content)
                except Exception:
                    pass
            elif whole_result:
                modified_files += 1
                if not dry_run:
                    try:
                        with open(out_path, "w", encoding="utf-8", newline="") as f:
                            f.write(new_str)
                    except Exception:
                        pass

    # If modify_step directory didn't exist at all, but we need to create content.md or output.txt:
    if modify_step is not None and (new_web_content is not None or new_str):
        modify_dir = os.path.join(steps_dir, str(modify_step))
        if not os.path.exists(modify_dir) and not dry_run:
            try:
                os.makedirs(modify_dir, exist_ok=True)
                if new_web_content is not None:
                    with open(os.path.join(modify_dir, "content.md"), "w", encoding="utf-8") as f:
                        f.write(new_web_content)
                    modified_files += 1
                if whole_result:
                    with open(os.path.join(modify_dir, "output.txt"), "w", encoding="utf-8", newline="") as f:
                        f.write(new_str)
                    modified_files += 1
            except Exception:
                pass

    return purged_dirs, modified_files, deleted_files


def step_records(base_dir: str, conv_id: str, step_idx: int | None = None) -> dict[int, list[dict]]:
    """
    The transcript records of each step, from transcript_full.jsonl and then transcript.jsonl, in file order, which
    is the order detect_step_info consults them in. With step_idx, only that step's records are kept.
    """
    records = {}
    for name in ("transcript_full.jsonl", "transcript.jsonl"):
        path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", name)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                idx = data.get("step_index")
                if step_idx is None or idx == step_idx:
                    records.setdefault(idx, []).append(data)
    return records


def detect_step_info(base_dir: str, conv_id: str, step_idx: int,
                     records: dict[int, list[dict]] | None = None) -> tuple[str, str | None]:
    """
    Detects whether a step is a prompt (USER_INPUT), a read tool call (view_file, etc.),
    a command tool call (run_command, etc.), another tool call, a model response,
    or a tool result. records, from step_records, saves reading the transcripts again
    when many steps are classified.
    Returns:
        (category, detail)
        - ("prompt", None)
        - ("tool_call_read", "<tool_name>")
        - ("tool_call_command", "<tool_name>")
        - ("tool_call_other", "<tool_name>")
        - ("model_response", None)
        - ("tool_result", None)
        - ("unknown", str(step_type))
    """
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    if not os.path.exists(conv_db_path):
        raise FileNotFoundError(f"Conversation database not found: {conv_db_path}")

    with open_database(conv_db_path) as conn:
        cur = conn.cursor()
        row = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (step_idx,)).fetchone()
        if not row:
            max_idx = cur.execute("SELECT MAX(idx) FROM steps").fetchone()[0]
            raise ValueError(f"Step {step_idx} does not exist in conversation {conv_id} (max step is {max_idx}).")
        idx, step_type, payload = row

    if step_type == STEP_TYPE_USER_INPUT:
        return ("prompt", None)

    if step_type in (132, 5):
        return ("tool_result", None)

    def lines_of_step() -> list[dict]:
        found = records if records is not None else step_records(base_dir, conv_id, step_idx)
        return found.get(step_idx, [])

    if step_type == 101:
        # Step type 101 represents SYSTEM_MESSAGE / subagent report / background task notification
        sender = None
        msg_id = None
        if payload:
            msg_id, p_sender, _ = extract_subagent_msg_info(payload)
            if p_sender and p_sender != conv_id and p_sender != "system":
                sender = p_sender
            if not sender:
                m = re.search(rb"sender=([^\s\"\'<>]+?task-\d+)", payload)
                if m:
                    sender = m.group(1).decode("utf-8", errors="ignore")
            if not sender:
                m = re.search(rb"sender=([0-9a-fA-F-]{36})", payload)
                if m:
                    cand = m.group(1).decode("utf-8")
                    if cand != conv_id:
                        sender = cand

        if not sender:
            for data in lines_of_step():
                c = data.get("content", "")
                if not isinstance(c, str):
                    continue
                m = re.search(r"sender=([^\s\"\'<>]+?task-\d+)", c)
                if m:
                    sender = m.group(1)
                    break
                m = re.search(r"sender=([0-9a-fA-F-]{36})", c)
                if m and m.group(1) != conv_id:
                    sender = m.group(1)
                    break

        # Only this step's own message file can identify it. Any other file belongs to a different message.
        if not sender and msg_id:
            own_file = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages", f"{msg_id}.json")
            try:
                with open(own_file, "r", encoding="utf-8") as f:
                    file_sender = json.load(f).get("sender")
            except (OSError, ValueError, AttributeError):
                file_sender = None
            if file_sender and file_sender != conv_id and file_sender != "system":
                sender = file_sender

        if sender:
            if "task-" in sender:
                return ("task_notification", sender)
            return ("subagent_report", sender)
        return ("system_message", "system")

    if step_type == STEP_TYPE_MODEL_RESPONSE:
        # The first record of the step that can be read decides
        for data in lines_of_step():
            try:
                tool_calls = data.get("tool_calls") or []
                if tool_calls:
                    tname = tool_calls[0].get("name", "")
                    if tname in READ_TOOLS:
                        return ("tool_call_read", tname)
                    if tname in COMMAND_TOOLS:
                        return ("tool_call_command", tname)
                    if tname in WRITE_TOOLS:
                        return ("tool_call_write", tname)
                    if tname in WEB_TOOLS:
                        return ("tool_call_web", tname)
                    if tname in INQUIRY_TOOLS:
                        return ("tool_call_inquiry", tname)
                    if tname in TASK_TOOLS:
                        return ("tool_call_task", tname)
                    return ("tool_call_other", tname or "unknown_tool")
                return ("model_response", None)
            except (AttributeError, TypeError, KeyError, IndexError):
                continue

        # Fallback to inspecting payload
        if payload:
            for rt in [b"view_file", b"read_file", b"list_directory", b"list_dir", b"grep_search", b"find_by_name"]:
                if rt in payload:
                    return ("tool_call_read", rt.decode("utf-8", errors="ignore"))
            for ct in [b"run_command", b"send_command_input"]:
                if ct in payload:
                    return ("tool_call_command", ct.decode("utf-8", errors="ignore"))
            for wt in [b"write_to_file", b"write_file", b"replace_file_content", b"edit_file"]:
                if wt in payload:
                    return ("tool_call_write", wt.decode("utf-8", errors="ignore"))
            for wbt in [b"search_web", b"read_url_content"]:
                if wbt in payload:
                    return ("tool_call_web", wbt.decode("utf-8", errors="ignore"))
            for it in [b"ask_question"]:
                if it in payload:
                    return ("tool_call_inquiry", it.decode("utf-8", errors="ignore"))
            for tt in [b"manage_task", b"schedule"]:
                if tt in payload:
                    return ("tool_call_task", tt.decode("utf-8", errors="ignore"))

        return ("model_response", None)


    return ("unknown", str(step_type))


def execute_rewind(base_dir: str, conv_id: str, target_step: int, dry_run: bool = False, source_base_dir: str = None, arm_running: bool = False, source_conv_id: str = None):
    """Rewinds conversation state: truncates DB, transcripts, chunks, and history."""
    if not dry_run:
        refuse_if_open(base_dir, conv_id)
    src_cid = source_conv_id or conv_id
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    proto_cache_path = os.path.join(base_dir, "jetbox_summaries_proto.pb")
    presence_lock_path = os.path.join(base_dir, "presence", f"{conv_id}.lock")

    transcript_full_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    chunks_full_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    chunks_compact_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    history_path = os.path.join(base_dir, "history.jsonl")
    messages_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")
    steps_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps")

    read_db_path = conv_db_path
    if dry_run and source_base_dir:
        read_db_path = os.path.join(source_base_dir, "conversations", f"{src_cid}.db")

    with open_database(read_db_path) as conn:
        cur = conn.cursor()

        # Verify target step existence
        existing = cur.execute("SELECT idx FROM steps WHERE idx = ?", (target_step,)).fetchone()
        if not existing:
            max_idx = cur.execute("SELECT MAX(idx) FROM steps").fetchone()[0]
            print(f"Warning: Step {target_step} does not exist in DB (current max step is {max_idx}).")

        # Count steps that will remain
        remaining_steps = cur.execute("SELECT COUNT(*) FROM steps WHERE idx < ?", (target_step,)).fetchone()[0]
        steps_to_delete = cur.execute("SELECT COUNT(*) FROM steps WHERE idx >= ?", (target_step,)).fetchone()[0]

        # Calculate remaining model turns (step_type == 15) to trim gen_metadata and executor_metadata
        remaining_model_turns = cur.execute(
            "SELECT COUNT(*) FROM steps WHERE step_type = ? AND idx < ?",
            (STEP_TYPE_MODEL_RESPONSE, target_step)
        ).fetchone()[0]

        # Calculate last user input step remaining
        last_user_input = cur.execute(
            "SELECT MAX(idx) FROM steps WHERE step_type = ? AND idx < ?",
            (STEP_TYPE_USER_INPUT, target_step)
        ).fetchone()[0]
        if last_user_input is None:
            last_user_input = -1

        # Identify cutoff timestamp and prompts from transcript_full
        src_transcript_full = transcript_full_path
        if not os.path.exists(src_transcript_full) and source_base_dir:
            src_transcript_full = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")

        cutoff_ms, prompt_cutoff_ms, rewound_prompts = discarded_timeline(src_transcript_full, target_step)
        # Inspect other DB tables
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        parent_refs_to_delete = 0
        if "parent_references" in tables:
            parent_refs_to_delete = cur.execute("SELECT COUNT(*) FROM parent_references WHERE idx >= ?", (target_step,)).fetchone()[0]
        battle_infos_to_delete = 0
        if "battle_mode_infos" in tables:
            battle_infos_to_delete = cur.execute("SELECT COUNT(*) FROM battle_mode_infos WHERE idx >= ?", (target_step,)).fetchone()[0]

        # File paths to inspect for dry_run
        src_dir = source_base_dir if (dry_run and source_base_dir) else base_dir
        inspect_tf_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")
        inspect_tc_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript.jsonl")
        inspect_chunks_full = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript_full")
        inspect_chunks_comp = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript")
        inspect_history_path = os.path.join(src_dir, "history.jsonl")
        inspect_steps_dir = os.path.join(src_dir, "brain", src_cid, ".system_generated", "steps")

        kept_ids = kept_message_ids(cur, target_step - 1)
        redeliver_ids = discarded_message_ids(cur, target_step - 1)
        if dry_run:
            purge_messages_after_cut(os.path.join(src_dir, "brain", src_cid, ".system_generated", "messages"), cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids, dry_run=True)
            tf_del = count_or_truncate_jsonl(inspect_tf_path, target_step, dry_run=True)
            tc_del = count_or_truncate_jsonl(inspect_tc_path, target_step, dry_run=True)
            cf_del_lines, cf_del_files = count_or_truncate_chunks(inspect_chunks_full, target_step, dry_run=True)
            cc_del_lines, cc_del_files = count_or_truncate_chunks(inspect_chunks_comp, target_step, dry_run=True)
            hist_del = count_or_filter_history(inspect_history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=True, prompt_cutoff_ms=prompt_cutoff_ms)
            st_del, _, _ = sync_or_prune_step_dirs(inspect_steps_dir, target_step, dry_run=True)

            if source_conv_id:
                print(f"[DRY-RUN] Target Conversation ID: {conv_id} (Forked from {source_conv_id})")
            else:
                print(f"[DRY-RUN] Conversation ID: {conv_id}")
            target_desc = f"delete steps >= {target_step} (before Model Response)" if arm_running else f"delete steps >= {target_step}"
            print(f"[DRY-RUN] Rewind target: {target_desc}")
            print(f"[DRY-RUN] Steps remaining: {remaining_steps}")
            print(f"[DRY-RUN] Steps to be deleted from DB: {steps_to_delete}")
            remove_future_subagents(src_dir, src_cid, target_step - 1, dry_run=True)
            print(f"[DRY-RUN] gen_metadata / executor_metadata turns remaining: {remaining_model_turns}")
            if parent_refs_to_delete:
                print(f"[DRY-RUN] parent_references entries to be deleted: {parent_refs_to_delete}")
            if battle_infos_to_delete:
                print(f"[DRY-RUN] battle_mode_infos entries to be deleted: {battle_infos_to_delete}")
            print(f"[DRY-RUN] Lines to truncate in transcript_full.jsonl: {tf_del}")
            print(f"[DRY-RUN] Lines to truncate in transcript.jsonl: {tc_del}")
            print(f"[DRY-RUN] Chunks to truncate: {cf_del_lines + cc_del_lines} lines (delete {cf_del_files + cc_del_files} empty chunk files)")
            print(f"[DRY-RUN] Entries to filter from history.jsonl: {hist_del}")
            if st_del:
                print(f"[DRY-RUN] Step artifact directories to purge: {st_del}")
            if os.path.exists(presence_lock_path) or (source_base_dir and os.path.exists(os.path.join(source_base_dir, "presence", f"{conv_id}.lock"))):
                print(f"[DRY-RUN] Presence lock would be removed: {conv_id}.lock")
            if arm_running:
                print(f"[DRY-RUN] Armed conversation_summaries.db (step_count={remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1)")
            else:
                print(f"[DRY-RUN] Summary step_count will be set to: {remaining_steps}")
                print(f"[DRY-RUN] Summary last_user_input_step_index will be set to: {last_user_input}")
            return


        # 1. Update conversations/<id>.db
        cur.execute("DELETE FROM steps WHERE idx >= ?", (target_step,))
        trim_turn_metadata(cur)
        if "parent_references" in tables:
            cur.execute("DELETE FROM parent_references WHERE idx >= ?", (target_step,))
        if "battle_mode_infos" in tables:
            cur.execute("DELETE FROM battle_mode_infos WHERE idx >= ?", (target_step,))

    # 2. Update conversation_summaries.db
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as s_conn:
            s_cur = s_conn.cursor()
            if arm_running:
                s_cur.execute("""
                    UPDATE conversation_summaries
                    SET step_count = ?,
                        last_user_input_step_index = ?,
                        status = 'CASCADE_RUN_STATUS_RUNNING',
                        not_fully_idle = 1,
                        raw_summary = NULL
                    WHERE conversation_id = ?
                """, (remaining_steps, last_user_input, conv_id))
            else:
                s_cur.execute("""
                    UPDATE conversation_summaries
                    SET step_count = ?,
                        last_user_input_step_index = ?,
                        raw_summary = NULL
                    WHERE conversation_id = ?
                """, (remaining_steps, last_user_input, conv_id))
                # An earlier command may have marked the session as running, and nothing is running now
                columns = {row[1] for row in s_cur.execute("PRAGMA table_info(conversation_summaries)").fetchall()}
                if {"status", "not_fully_idle"} <= columns:
                    s_cur.execute("""
                        UPDATE conversation_summaries
                        SET status = 'CASCADE_RUN_STATUS_IDLE',
                            not_fully_idle = 0
                        WHERE conversation_id = ?
                    """, (conv_id,))

    # 3. Truncate transcript files
    tf_removed = count_or_truncate_jsonl(transcript_full_path, target_step, dry_run=False)
    tc_removed = count_or_truncate_jsonl(transcript_compact_path, target_step, dry_run=False)

    # 4. Truncate chunk files
    cf_rem, cf_del = count_or_truncate_chunks(chunks_full_dir, target_step, dry_run=False)
    cc_rem, cc_del = count_or_truncate_chunks(chunks_compact_dir, target_step, dry_run=False)

    # 5. Filter history.jsonl
    hist_removed = count_or_filter_history(history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=False, prompt_cutoff_ms=prompt_cutoff_ms)

    # 6. Remove presence lock and proto cache file
    if os.path.exists(proto_cache_path):
        os.remove(proto_cache_path)
    if os.path.exists(presence_lock_path):
        try:
            os.remove(presence_lock_path)
        except OSError:
            pass

    # 7. Remove system messages generated at or after cutoff
    messages_removed = purge_messages_after_cut(messages_dir, cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids)

    # 8. Prune post-rewind step output artifact directories
    steps_purged, _, _ = sync_or_prune_step_dirs(steps_dir, target_step, dry_run=False)
    remove_future_subagents(base_dir, conv_id, target_step - 1)

    # 9. Prune post-rewind background task logs
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    tasks_purged = prune_tasks_dir(tasks_dir, target_step, dry_run=False)

    target_label = f"to before Model Response (Step {target_step})" if arm_running else f"to before step {target_step}"
    print(f"Successfully rewound conversation {conv_id} {target_label}:")
    print(f"  - Deleted {steps_to_delete} step(s) from 'steps' table.")
    print(f"  - Remaining steps count: {remaining_steps} (steps 0 to {target_step - 1}).")
    print(f"  - Truncated {tf_removed} line(s) from transcript_full.jsonl and {tc_removed} line(s) from transcript.jsonl.")
    if cf_rem + cc_rem > 0 or cf_del + cc_del > 0:
        print(f"  - Cleaned chunk logs: truncated {cf_rem + cc_rem} record(s), purged {cf_del + cc_del} empty chunk file(s).")
    if hist_removed > 0:
        print(f"  - Filtered {hist_removed} discarded entry(ies) from history.jsonl.")
    if messages_removed > 0:
        print(f"  - Purged {messages_removed} post-rewind system message(s).")
    if steps_purged > 0:
        print(f"  - Purged {steps_purged} post-rewind step output artifact directory(ies).")
    if arm_running:
        print(f"  - Armed conversation_summaries.db (step_count={remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1).")
    else:
        print(f"  - Updated conversation_summaries.db (step_count={remaining_steps}, last_user_input={last_user_input}).")
    print(f"  - Purged protobuf summary cache: jetbox_summaries_proto.pb.")
    print("\nYou can now resume Antigravity with:")
    print(f"  {resume_command(base_dir, conv_id)}")


# How the result of a real background launch starts. Output that merely mentions a task does not start this way.
BACKGROUND_LAUNCH = re.compile(
    r"(?:Created At: [^\n]*\n)?(?:Completed At: [^\n]*\n)?\n*Tool is running as a background task with task id: \S*?(task-\d+)"
)


def has_background_record(payload: bytes | None) -> bool:
    """Tells whether a result holds Field 148, the record of a background task. Many real launches have none."""
    try:
        return any(fn == 148 for fn, _, _ in parse_fields(payload or b""))
    except ValueError:
        return False


def find_last_result_step(cur: sqlite3.Cursor, transcript_path: str, call_step: int) -> int:
    """
    Returns the last result step of a tool call step. A step making several calls has one result
    per call straight after it, and all must survive a cut, or the calls would be left without results.
    """
    call_count = 1
    if os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("step_index") == call_step:
                    call_count = len(record.get("tool_calls") or []) or 1
                    break

    last_result = call_step + 1
    for step in range(call_step + 2, call_step + call_count + 1):
        row = cur.execute("SELECT step_type FROM steps WHERE idx = ?", (step,)).fetchone()
        if not row or row[0] not in (132, 5):
            break
        last_result = step
    return last_result


def find_launched_task(transcript_path: str, result_step: int, payload: bytes | None) -> str | None:
    """Returns the background task a command result started, or None if the result started none."""
    content = extract_content_from_transcript(transcript_path, result_step) or ""
    match = BACKGROUND_LAUNCH.match(content)
    if match:
        return match.group(1)
    if not has_background_record(payload):
        return None
    match = re.search(r"task-(\d+)", content)
    if match:
        return f"task-{match.group(1)}"
    match = re.search(rb"task-(\d+)", payload)
    return f"task-{match.group(1).decode('utf-8')}" if match else None


def execute_tool_intervene(base_dir: str, conv_id: str, target_step: int,
                           tool_name: str = "tool",
                           replace_old: str = None, replace_new: str = None,
                           replace_text: str = None, replace_file: str = None,
                           simulate_error: str = None,
                           error_output: str = None,
                           replace_web_content: str = None,
                           choice: str = None,
                           write_in: str = None,
                           dry_run: bool = False, source_base_dir: str = None,
                           source_conv_id: str = None):
    """
    Executes Intervene Mode on a tool call at target_step:
      - Category A: Read tools (view_file, etc.)
      - Category B: Write tools (write_to_file, etc.)
      - Category C: Command tools (run_command, etc.)
      - Category D: Web tools (search_web, read_url_content)
      - Category E: Inquiry tools (ask_question)
    Overwrites tool result at target_step + 1 with modified observation or simulated error,
    updates / prunes content.md and output.txt, truncates downstream steps (> target_step + 1),
    and arms conversation state.
    """
    if not dry_run:
        refuse_if_open(base_dir, conv_id)
    result_step = target_step + 1
    src_cid = source_conv_id or conv_id
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    proto_cache_path = os.path.join(base_dir, "jetbox_summaries_proto.pb")
    presence_lock_path = os.path.join(base_dir, "presence", f"{conv_id}.lock")

    transcript_full_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    chunks_full_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    chunks_compact_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    history_path = os.path.join(base_dir, "history.jsonl")
    messages_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")
    steps_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps")

    read_db_path = conv_db_path
    if dry_run and source_base_dir:
        read_db_path = os.path.join(source_base_dir, "conversations", f"{src_cid}.db")

    with open_database(read_db_path) as conn:
        cur = conn.cursor()

        # Verify target_step and result_step existence
        row_target = cur.execute("SELECT idx, step_type FROM steps WHERE idx = ?", (target_step,)).fetchone()
        if not row_target:
            raise ValueError(f"Target step {target_step} does not exist in DB.")

        row_result = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (result_step,)).fetchone()
        if not row_result:
            raise ValueError(f"Result step {result_step} does not exist in DB for tool call at step {target_step}.")
        _, r_step_type, orig_payload = row_result
        if r_step_type not in (132, 5):
            raise ValueError(f"Step {result_step} has step_type {r_step_type}, expected 132 or 5 (tool result for step {target_step}).")

        # Only a simulated command error means a background task never ran, which makes its log
        # obsolete. Anywhere else, "task-N" in a result is just text.
        src_tf = transcript_full_path
        if not os.path.exists(src_tf) and source_base_dir:
            src_tf = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")
        last_result_step = find_last_result_step(cur, src_tf, target_step)

        bg_task_id = None
        if simulate_error is not None and tool_name in COMMAND_TOOLS:
            bg_task_id = find_launched_task(src_tf, result_step, orig_payload)

        # Determine replacement strings and web content
        old_str = replace_old
        new_str = replace_new
        web_content_text = None
        err_detail = None
        inquiry_questions = None
        inquiry_resolved_selections = None

        if choice is not None or write_in is not None:
            src_for_qs = source_base_dir if source_base_dir else base_dir
            questions = extract_inquiry_questions(src_for_qs, src_cid, target_step, orig_payload)
            if not questions:
                questions = extract_inquiry_questions(base_dir, conv_id, target_step, orig_payload)
            if not questions:
                raise ValueError(f"Could not extract 'questions' schema from ask_question step {target_step}.")

            formatted_ans, _, resolved_selections = build_inquiry_answer(questions, choice_spec=choice, write_in_spec=write_in)
            new_str = formatted_ans
            inquiry_questions = questions
            inquiry_resolved_selections = resolved_selections

        elif replace_web_content:
            web_content_text = text_or_file(replace_web_content)[0]

        if simulate_error is not None:
            if tool_name in COMMAND_TOOLS:
                raw_err = str(simulate_error).strip() if (simulate_error is not True and simulate_error != "") else ""
                err_code = 1
                err_text = None
                if error_output is not None:
                    err_text = text_or_file(error_output)[0]
                    if raw_err.isdigit():
                        err_code = int(raw_err)
                elif replace_text is not None:
                    err_text = replace_text
                    if raw_err.isdigit():
                        err_code = int(raw_err)
                elif replace_file is not None:
                    if not os.path.exists(replace_file):
                        raise FileNotFoundError(f"Replacement file not found: {replace_file}")
                    with open(replace_file, "r", encoding="utf-8") as rf:
                        err_text = rf.read()
                    if raw_err.isdigit():
                        err_code = int(raw_err)
                elif ":" in raw_err and raw_err.split(":", 1)[0].isdigit():
                    code_part, text_part = raw_err.split(":", 1)
                    err_code = int(code_part)
                    err_text = text_part.strip()
                elif raw_err.isdigit():
                    err_code = int(raw_err)
                    err_text = ""
                elif raw_err:
                    err_text = raw_err
                    if "command not found" in raw_err.lower():
                        err_code = 127
                    else:
                        err_code = 1
                else:
                    err_code = 1
                    err_text = ""

                new_str = command_result_text(read_field(orig_payload, (140, 2, 1)), err_code, err_text).strip()
                err_detail = f"exit code {err_code}" + (f": {err_text.strip()}" if err_text else "")
            else:
                target_url = extract_url_from_step(source_base_dir or base_dir, src_cid, target_step, result_step, orig_payload)
                if not target_url:
                    target_url = "<URL>"
                err_val = str(simulate_error).strip()
                if not err_val:
                    err_val = "404"
                if err_val.isdigit() or (len(err_val) == 3 and err_val[0] in "12345"):
                    err_detail = f"failed to get URL {target_url}: status code {err_val}"
                elif "failed to" in err_val.lower() or "error" in err_val.lower() or "status code" in err_val.lower():
                    err_detail = err_val
                else:
                    err_detail = f"failed to get URL {target_url}: {err_val}"

                new_str = f"Encountered error in step execution: Failed to fetch document content at {target_url}: {err_detail}"

        elif replace_file:
            if not os.path.exists(replace_file):
                raise FileNotFoundError(f"Replacement file not found: {replace_file}")
            with open(replace_file, "r", encoding="utf-8") as f:
                content_from_file = f.read()
            new_str = content_from_file
        elif replace_text:
            new_str = replace_text

        # The agent reads the stored result, which real sessions fill with the page as well as a pointer to content.md.
        # So the page saved in content.md is looked for there and replaced. A result without it, such as one holding
        # only the pointer, is left alone: the agent reaches the page through content.md, and its layout is unknown.
        page_in_result = False
        if web_content_text is not None and not old_str and not new_str:
            saved_page_file = os.path.join(steps_dir, str(result_step), "content.md")
            if not os.path.exists(saved_page_file) and source_base_dir:
                saved_page_file = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "steps", str(result_step), "content.md")
            saved_page = None
            if os.path.exists(saved_page_file):
                with open(saved_page_file, "r", encoding="utf-8", newline="") as f:
                    saved_page = f.read()
            if saved_page and replace_in_result(orig_payload, saved_page.encode("utf-8"), web_content_text.encode("utf-8"))[1]:
                old_str = saved_page
                new_str = web_content_text
                page_in_result = True

        if not old_str and not new_str and web_content_text is None:
            raise ValueError(
                f"Intervene mode on step {target_step} ('{tool_name}') requires intervention content.\n"
                "Please provide --choice, --write-in, --replace-text, --replace-file, --replace-old/--replace-new, "
                "--simulate-error, or --replace-web-content."
            )

        if old_str and not new_str and web_content_text is None:
            raise ValueError(f"The replacement text is empty, so step {result_step} would not change. Nothing was changed.")

        # Without a search text, the new text replaces the whole result
        whole_result = not replace_old and not page_in_result
        count = 0
        new_payload = orig_payload
        # The same change, for the result's display copy in steps.render_info
        render_change = None
        if new_str:
            if not old_str:
                extracted = None
                # 1. Try checking steps/<result_step>/output.txt
                step_out_file = os.path.join(steps_dir, str(result_step), "output.txt")
                if not os.path.exists(step_out_file) and source_base_dir:
                    step_out_file = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "steps", str(result_step), "output.txt")
                if os.path.exists(step_out_file):
                    try:
                        # newline="" keeps CRLF line endings, or the text would no longer match the stored result
                        with open(step_out_file, "r", encoding="utf-8", newline="") as f:
                            extracted = f.read()
                    except Exception:
                        pass

                # 2. Try field 14.4 (for view_file)
                if not extracted:
                    extracted = find_field_14_4(orig_payload)

                # 2.5 Try field 140.2 (for generic / inquiry / command observation)
                if not extracted:
                    extracted = find_field_140_2(orig_payload)

                # 3. Try transcript_full
                if not extracted:
                    src_tf = transcript_full_path
                    if not os.path.exists(src_tf) and source_base_dir:
                        src_tf = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")
                    extracted = extract_content_from_transcript(src_tf, result_step)
                    if extracted:
                        m = re.match(r"Created At: [^\n]+\nCompleted At: [^\n]+\n+(.*)", extracted, re.DOTALL)
                        if m:
                            extracted = m.group(1)

                if extracted:
                    old_str = extracted

            if tool_name in COMMAND_TOOLS and simulate_error is not None:
                has_f148 = False
                try:
                    has_f148 = any(fn == 148 for fn, wt, val in parse_fields(orig_payload))
                except Exception:
                    pass
                new_payload, proto_mod = update_command_result_payload(
                    orig_payload,
                    exit_code=err_code,
                    error_output=err_text if err_text is not None else "",
                    strip_background=bool(bg_task_id) or has_f148
                )
                if proto_mod:
                    count += 1
                    render_change = lambda data: update_render_record(data, err_code, (err_text or "").strip())
            elif whole_result:
                new_payload, count = set_result_text(orig_payload, new_str)
                render_change = lambda data: set_result_text(data, new_str, RENDER_INFO_PATH)[0]

            if count == 0:
                if not old_str:
                    raise ValueError(
                        f"Could not automatically detect original observation in step {result_step} payload. Please provide --replace-old."
                    )
                pair = (old_str.encode("utf-8"), new_str.encode("utf-8"))
                new_payload, count = replace_in_result(orig_payload, *pair)
                if count == 0:
                    pair = (old_str.strip().encode("utf-8"), new_str.strip().encode("utf-8"))
                    new_payload, count = replace_in_result(orig_payload, *pair)
                arguments = tool_argument_values(orig_payload)
                render_change = lambda data: replace_in_result(data, pair[0], pair[1], RENDER_INFO_PATH, arguments)[0]

            if tool_name in INQUIRY_TOOLS and inquiry_questions and inquiry_resolved_selections:
                new_payload, entry_count = update_inquiry_entries(new_payload, inquiry_questions, inquiry_resolved_selections)
                count += entry_count

            if count == 0:
                raise ValueError(f"Could not find '{clean_preview(old_str, 50)}' in step {result_step}, so the replacement was not applied. Nothing was changed.")

        # Steps count calculation
        remaining_steps = cur.execute("SELECT COUNT(*) FROM steps WHERE idx <= ?", (last_result_step,)).fetchone()[0]
        steps_to_delete = cur.execute("SELECT COUNT(*) FROM steps WHERE idx > ?", (last_result_step,)).fetchone()[0]

        remaining_model_turns = cur.execute(
            "SELECT COUNT(*) FROM steps WHERE step_type = ? AND idx <= ?",
            (STEP_TYPE_MODEL_RESPONSE, last_result_step)
        ).fetchone()[0]

        last_user_input = cur.execute(
            "SELECT MAX(idx) FROM steps WHERE step_type = ? AND idx <= ?",
            (STEP_TYPE_USER_INPUT, last_result_step)
        ).fetchone()[0]
        if last_user_input is None:
            last_user_input = -1

        # Cutoff timestamp for history and messages: timestamp after result_step
        src_transcript_full = transcript_full_path
        if not os.path.exists(src_transcript_full) and source_base_dir:
            src_transcript_full = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")

        cutoff_ms, prompt_cutoff_ms, rewound_prompts = discarded_timeline(src_transcript_full, last_result_step + 1)
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        parent_refs_to_delete = 0
        if "parent_references" in tables:
            parent_refs_to_delete = cur.execute("SELECT COUNT(*) FROM parent_references WHERE idx > ?", (last_result_step,)).fetchone()[0]
        battle_infos_to_delete = 0
        if "battle_mode_infos" in tables:
            battle_infos_to_delete = cur.execute("SELECT COUNT(*) FROM battle_mode_infos WHERE idx > ?", (last_result_step,)).fetchone()[0]

        # Dry run paths
        src_dir = source_base_dir if (dry_run and source_base_dir) else base_dir
        inspect_tf_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")
        inspect_tc_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript.jsonl")
        inspect_chunks_full = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript_full")
        inspect_chunks_comp = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript")
        inspect_history_path = os.path.join(src_dir, "history.jsonl")
        inspect_steps_dir = os.path.join(src_dir, "brain", src_cid, ".system_generated", "steps")

        kept_ids = kept_message_ids(cur, last_result_step)
        redeliver_ids = discarded_message_ids(cur, last_result_step)
        if dry_run:
            purge_messages_after_cut(os.path.join(src_dir, "brain", src_cid, ".system_generated", "messages"), cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids, dry_run=True)
            tf_del = modify_or_truncate_jsonl(inspect_tf_path, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=True, whole_result=whole_result)
            tc_del = modify_or_truncate_jsonl(inspect_tc_path, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=True, whole_result=whole_result)
            cf_del_lines, cf_del_files = modify_or_truncate_chunks(inspect_chunks_full, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=True, whole_result=whole_result)
            cc_del_lines, cc_del_files = modify_or_truncate_chunks(inspect_chunks_comp, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=True, whole_result=whole_result)
            hist_del = count_or_filter_history(inspect_history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=True, prompt_cutoff_ms=prompt_cutoff_ms)
            st_del, st_mod, st_rem_files = sync_or_prune_step_dirs(
                inspect_steps_dir,
                last_result_step,
                modify_step=result_step,
                old_str=old_str,
                new_str=new_str,
                new_web_content=web_content_text,
                delete_web_content=(simulate_error is not None),
                dry_run=True,
                whole_result=whole_result
            )

            if source_conv_id:
                print(f"[DRY-RUN] Target Conversation ID: {conv_id} (Forked from {source_conv_id})")
            else:
                print(f"[DRY-RUN] Conversation ID: {conv_id}")
            print(f"[DRY-RUN] Intervene Mode: Tool Call Step {target_step} ({tool_name}) -> Tool Result Step {result_step}")
            if simulate_error is not None:
                if tool_name in COMMAND_TOOLS:
                    print(f"[DRY-RUN] Simulating command execution error: '{clean_preview(new_str, 70)}'")
                else:
                    print(f"[DRY-RUN] Simulating web fetch error: '{clean_preview(new_str, 70)}'")
            elif tool_name in INQUIRY_TOOLS and (choice or write_in):
                desc_type = f"Choice '{choice}'" if choice else f"Write-in '{write_in}'"
                print(f"[DRY-RUN] Inquiry resolution ({desc_type}): '{clean_preview(new_str, 70)}'")
                print(f"[DRY-RUN] Protobuf payload substitutions: {count}")
            elif old_str or new_str:
                print(f"[DRY-RUN] String replacement: '{clean_preview(old_str or '', 50)}' -> '{clean_preview(new_str or '', 50)}'")
                print(f"[DRY-RUN] Protobuf payload substitutions: {count}")
            if web_content_text is not None:
                print(f"[DRY-RUN] Web content replacement: steps/{result_step}/content.md ({len(web_content_text)} chars)")
            if bg_task_id:
                print(f"[DRY-RUN] Would remove background task log: tasks/{bg_task_id}.log")
                print(f"[DRY-RUN] Would remove background task messages for: {bg_task_id}")
            print(f"[DRY-RUN] Steps remaining: {remaining_steps} (steps 0 to {last_result_step})")
            print(f"[DRY-RUN] Steps to be deleted from DB: {steps_to_delete}")
            remove_future_subagents(src_dir, src_cid, last_result_step, dry_run=True)
            print(f"[DRY-RUN] gen_metadata / executor_metadata turns remaining: {remaining_model_turns}")
            if parent_refs_to_delete:
                print(f"[DRY-RUN] parent_references entries to be deleted: {parent_refs_to_delete}")
            if battle_infos_to_delete:
                print(f"[DRY-RUN] battle_mode_infos entries to be deleted: {battle_infos_to_delete}")
            print(f"[DRY-RUN] Lines to truncate in transcript_full.jsonl: {tf_del}")
            print(f"[DRY-RUN] Lines to truncate in transcript.jsonl: {tc_del}")
            print(f"[DRY-RUN] Chunks to truncate: {cf_del_lines + cc_del_lines} lines (delete {cf_del_files + cc_del_files} empty chunk files)")
            print(f"[DRY-RUN] Entries to filter from history.jsonl: {hist_del}")
            if st_mod:
                print(f"[DRY-RUN] Step artifact files to update (steps/{result_step}/output.txt / content.md): {st_mod}")
            if st_rem_files:
                print(f"[DRY-RUN] Step artifact files to delete (steps/{result_step}/content.md): {st_rem_files}")
            if st_del:
                print(f"[DRY-RUN] Downstream step artifact directories to purge: {st_del}")
            print(f"[DRY-RUN] Summary step_count will be set to: {remaining_steps}")
            print(f"[DRY-RUN] Summary last_user_input_step_index will be set to: {last_user_input}")
            print(f"[DRY-RUN] Summary status will be set to: 'CASCADE_RUN_STATUS_RUNNING'")
            print(f"[DRY-RUN] Summary not_fully_idle will be set to: 1")
            return


        # 1. Update conversations/<id>.db
        cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (new_payload, result_step))
        if render_change:
            update_render_info(cur, result_step, render_change)
        cur.execute("DELETE FROM steps WHERE idx > ?", (last_result_step,))
        trim_turn_metadata(cur)
        if "parent_references" in tables:
            cur.execute("DELETE FROM parent_references WHERE idx > ?", (last_result_step,))
        if "battle_mode_infos" in tables:
            cur.execute("DELETE FROM battle_mode_infos WHERE idx > ?", (last_result_step,))

    # 2. Update conversation_summaries.db
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as s_conn:
            s_cur = s_conn.cursor()
            s_cur.execute("""
                UPDATE conversation_summaries
                SET step_count = ?,
                    last_user_input_step_index = ?,
                    status = 'CASCADE_RUN_STATUS_RUNNING',
                    not_fully_idle = 1,
                    raw_summary = NULL
                WHERE conversation_id = ?
            """, (remaining_steps, last_user_input, conv_id))

    # 3. Modify and truncate transcripts
    tf_removed = modify_or_truncate_jsonl(transcript_full_path, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=False, whole_result=whole_result)
    tc_removed = modify_or_truncate_jsonl(transcript_compact_path, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=False, whole_result=whole_result)

    # 4. Modify and truncate chunk files
    cf_rem, cf_del = modify_or_truncate_chunks(chunks_full_dir, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=False, whole_result=whole_result)
    cc_rem, cc_del = modify_or_truncate_chunks(chunks_compact_dir, last_result_step, modify_step=result_step, old_str=old_str, new_str=new_str, dry_run=False, whole_result=whole_result)

    # 5. Filter history.jsonl
    hist_removed = count_or_filter_history(history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=False, prompt_cutoff_ms=prompt_cutoff_ms)

    # 6. Remove presence lock and proto cache file
    if os.path.exists(proto_cache_path):
        os.remove(proto_cache_path)
    if os.path.exists(presence_lock_path):
        try:
            os.remove(presence_lock_path)
        except OSError:
            pass

    # 7. Remove system messages generated at or after cutoff
    messages_removed = purge_messages_after_cut(messages_dir, cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids)

    remove_future_subagents(base_dir, conv_id, last_result_step)

    # 8. Synchronize and prune step output artifacts
    st_purged, st_updated, st_removed_files = sync_or_prune_step_dirs(
        steps_dir,
        last_result_step,
        modify_step=result_step,
        old_str=old_str,
        new_str=new_str,
        new_web_content=web_content_text,
        delete_web_content=(simulate_error is not None and tool_name not in COMMAND_TOOLS),
        dry_run=False,
        whole_result=whole_result
    )

    # 9. Prune downstream background task logs and clean up converted background task
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    tasks_purged = prune_tasks_dir(tasks_dir, last_result_step + 1, dry_run=False)
    if bg_task_id:
        bg_task_log = os.path.join(tasks_dir, f"{bg_task_id}.log")
        if os.path.exists(bg_task_log):
            try:
                os.remove(bg_task_log)
                tasks_purged += 1
            except OSError:
                pass
        if os.path.isdir(messages_dir):
            for mf in files_in(messages_dir, "*.json"):
                if os.path.basename(mf) == "read.json":
                    continue
                try:
                    with open(mf, "r", encoding="utf-8") as f:
                        md = json.load(f)
                    if bg_task_id in str(md.get("sender", "")) or bg_task_id in str(md.get("content", "")):
                        os.remove(mf)
                        messages_removed += 1
                except Exception:
                    pass
            prune_orphan_read_json(messages_dir)

    print(f"Successfully executed Intervene Mode on conversation {conv_id} at Step {target_step} ({tool_name}):")
    if new_str:
        print(f"  - Modified step_payload of Step {result_step} (Tool Result) with {count} substitution(s).")
    if simulate_error is not None:
        if tool_name in COMMAND_TOOLS:
            print(f"  - Simulated command exit error: '{err_detail}'.")
        else:
            print(f"  - Simulated tool execution error: '{err_detail}'.")
    if bg_task_id:
        print(f"  - Cleaned background task artifacts for '{bg_task_id}' (converted to synchronous result).")
    if web_content_text is not None:
        print(f"  - Updated web content artifact: steps/{result_step}/content.md ({len(web_content_text)} bytes).")
        if not new_str:
            print("  - Note: the saved page is not in the stored result, so the result was left as it is. Use --replace-text to change it.")
    print(f"  - Deleted {steps_to_delete} downstream step(s) from 'steps' table.")
    print(f"  - Remaining steps count: {remaining_steps} (steps 0 to {last_result_step}).")
    print(f"  - Truncated {tf_removed} line(s) from transcript_full.jsonl and {tc_removed} line(s) from transcript.jsonl.")
    if cf_rem + cc_rem > 0 or cf_del + cc_del > 0:
        print(f"  - Cleaned chunk logs: truncated {cf_rem + cc_rem} record(s), purged {cf_del + cc_del} empty chunk file(s).")
    if hist_removed > 0:
        print(f"  - Filtered {hist_removed} discarded entry(ies) from history.jsonl.")
    if messages_removed > 0:
        print(f"  - Purged {messages_removed} post-rewind system message(s).")
    if st_updated > 0:
        print(f"  - Updated step artifact(s) in steps/{result_step}/.")
    if st_removed_files > 0:
        print(f"  - Removed step artifact: steps/{result_step}/content.md.")
    if st_purged > 0:
        print(f"  - Purged {st_purged} downstream step output artifact directory(ies).")
    print(f"  - Armed conversation_summaries.db (step_count={remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1).")
    print(f"  - Purged protobuf summary cache: jetbox_summaries_proto.pb.")
    print(f"  {resume_command(base_dir, conv_id)}")


def build_system_message_payload(conv_id: str, step_idx: int, msg_uuid: str, notice_text: str, iso_ts: str,
                                 sender: str = "system", priority: str = "MESSAGE_PRIORITY_LOW") -> bytes:
    """Builds raw protobuf bytes for a synthesized SYSTEM_MESSAGE (step_type = 101)."""
    now = time.time()
    ts_sec = int(now)
    ts_nano = int((now - ts_sec) * 1e9)
    ts_bytes = serialize_fields([(1, 0, ts_sec), (2, 0, ts_nano)])

    # Field 5: StepMetadata
    step_meta_fields = [
        (1, 2, ts_bytes),
        (3, 0, 5),
        (8, 2, ts_bytes),
        (12, 2, str(uuid.uuid4()).encode("utf-8")),
        (20, 2, serialize_fields([
            (1, 2, str(uuid.uuid4()).encode("utf-8")),
            (2, 0, step_idx),
            (3, 0, 1),
            (4, 2, conv_id.encode("utf-8")),
        ])),
        (32, 2, ts_bytes),
    ]
    meta_bytes = serialize_fields(step_meta_fields)

    # Field 114: SystemMessageDetails
    f1_text = f"[Message] timestamp={iso_ts} sender={sender} priority={priority} content={notice_text}"
    f2_render = serialize_fields([
        (1, 2, b"System Message"),
        (4, 0, 1),
        (10, 2, serialize_fields([(1, 2, notice_text.encode("utf-8"))])),
    ])
    f4_msg = serialize_fields([
        (1, 2, msg_uuid.encode("utf-8")),
        (2, 2, conv_id.encode("utf-8")),
        (3, 2, sender.encode("utf-8")),
        (5, 0, 1),
        (6, 2, ts_bytes),
        (11, 0, 1),
        (4, 2, notice_text.encode("utf-8")),
    ])
    field_114 = serialize_fields([
        (1, 2, f1_text.encode("utf-8")),
        (2, 2, f2_render),
        (4, 2, f4_msg),
    ])

    root = [
        (1, 0, 101),
        (4, 0, 3),
        (5, 2, meta_bytes),
        (114, 2, field_114),
    ]
    return serialize_fields(root)


def extract_subagent_msg_info(payload: bytes) -> tuple[str | None, str | None, str | None]:
    """
    Extracts (msg_uuid, sender_uuid, content) from a SYSTEM_MESSAGE (step_type = 101) payload (Field 114).
    """
    try:
        fields = parse_fields(payload)
        for fn, wt, val in fields:
            if fn == 114 and wt == 2 and isinstance(val, bytes):
                for sfn, swt, sval in parse_fields(val):
                    if sfn == 4 and swt == 2 and isinstance(sval, bytes):
                        msg_id = None
                        sender = None
                        content = None
                        for mfn, mwt, mval in parse_fields(sval):
                            if mfn == 1 and mwt == 2 and isinstance(mval, bytes):
                                msg_id = mval.decode("utf-8", errors="ignore")
                            elif mfn == 3 and mwt == 2 and isinstance(mval, bytes):
                                sender = mval.decode("utf-8", errors="ignore")
                            elif mfn == 4 and mwt == 2 and isinstance(mval, bytes):
                                content = mval.decode("utf-8", errors="ignore")
                        return msg_id, sender, content
    except Exception:
        pass
    return None, None, None


def extract_subagent_child_step(payload: bytes) -> int | None:
    """
    Extracts child_step_index from field 114.4.12.1.2 of a SYSTEM_MESSAGE (step_type = 101) payload.
    """
    try:
        fields = parse_fields(payload)
        for fn, wt, val in fields:
            if fn == 114 and wt == 2 and isinstance(val, bytes):
                for sfn, swt, sval in parse_fields(val):
                    if sfn == 4 and swt == 2 and isinstance(sval, bytes):
                        for mfn, mwt, mval in parse_fields(sval):
                            if mfn == 12 and mwt == 2 and isinstance(mval, bytes):
                                for tfn, twt, tval in parse_fields(mval):
                                    if tfn == 1 and twt == 2 and isinstance(tval, bytes):
                                        for cfn, cwt, cval in parse_fields(tval):
                                            if cfn == 2 and cwt == 0 and isinstance(cval, int):
                                                return cval
    except Exception:
        pass
    return None


# A string in a JSON text, and the colon that follows it when it is a key. Every string must match, keys too, so
# the search moves from one string to the next and never starts inside one.
JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"(\s*:)?')
# Where a message line keeps its text: after "content=", up to the end or, in a transcript, the closing tag
MESSAGE_CONTENT = r"content=({})(\n</SYSTEM_MESSAGE>)?\s*\Z"


def replace_report_text(text: str, old: str, new: str) -> tuple[str, int]:
    """
    Replaces a report in a text only where it stands as the report: the whole text, a JSON string whose whole value
    is the report, or what follows "content=" at the end of a message line. A short report such as "1" also appears
    in the timestamps and IDs around it, which must stay as they are. A JSON copy gets the new report escaped the
    way the document is written, or quotes and line breaks would break it. A field whose whole value merely equals
    the report, such as a tool name equal to it, cannot be told apart from a copy of the report.
    """
    if text == old:
        return new, 1
    try:
        document = json.loads(text)
    except ValueError:
        document = None
    if isinstance(document, (dict, list)):
        spelling, count = json_spelling(text), 0

        def swap(match):
            nonlocal count
            if match.group(1) is not None or json.loads(match.group(0)) != old:
                return match.group(0)
            count += 1
            return '"' + json_spellings(new)[spelling] + '"'

        return JSON_STRING.sub(swap, text), count
    match = re.search(MESSAGE_CONTENT.format(re.escape(old)), text)
    if match:
        return text[:match.start(1)] + new + text[match.end(1):], 1
    return text, 0


def replace_report_in_message(data: bytes, old: str, new: str, path: tuple[int, ...] = (),
                              keep: frozenset = frozenset()) -> tuple[bytes, int]:
    """
    Replaces a report wherever a stored step holds it as a report (see replace_report_text), recalculating the
    lengths around it. A value is taken for a message if it parses and writes back to the same bytes. Fields in
    keep, such as IDs, stay as they are.
    """
    if path in keep or not any(form.encode("utf-8") in data for form in [old, *json_spellings(old)]):
        return data, 0
    if path not in RESULT_TEXT_FIELDS:
        try:
            fields = parse_fields(data)
        except ValueError:
            fields = None
        if fields and serialize_fields(fields) == data:
            new_fields, total = [], 0
            for fn, wt, val in fields:
                if wt == 2:
                    val, count = replace_report_in_message(val, old, new, path + (fn,), keep)
                    total += count
                new_fields.append((fn, wt, val))
            return serialize_fields(new_fields), total
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data, 0
    new_text, count = replace_report_text(text, old, new)
    return new_text.encode("utf-8"), count


def replace_report_in_record(value, old: str, new: str):
    """Replaces a report in every text of a transcript record, where it stands as the report."""
    if isinstance(value, str):
        return replace_report_text(value, old, new)[0]
    if isinstance(value, list):
        return [replace_report_in_record(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: replace_report_in_record(item, old, new) for key, item in value.items()}
    return value


def change_report_in_lines(lines, cutoff_step: int, report_step: int | None, old: str, new: str) -> tuple[list[str], int]:
    """Keeps the records up to cutoff_step, replacing the whole report in the record of report_step."""
    kept, removed = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        idx = record.get("step_index") if isinstance(record, dict) else None
        if idx is not None and idx > cutoff_step:
            removed += 1
            continue
        if idx is not None and idx == report_step:
            changed = replace_report_in_record(record, old, new)
            if changed != record:
                line = json.dumps(changed, ensure_ascii=False) + "\n"
        kept.append(line if line.endswith("\n") else line + "\n")
    return kept, removed


def rewrite_jsonl(path: str, edit_lines, dry_run: bool = False) -> int:
    """Applies edit_lines to a transcript file. Returns the number of removed lines."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
        kept, removed = edit_lines(f)
    if not dry_run:
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept)
    return removed


def truncate_child_subagent(base_dir: str, child_uuid: str, child_step_index: int,
                            subagent_exit: str = "crash",
                            cutoff_ms: float = None,
                            cutoff_iso: str = None,
                            report_change: tuple[str, str] | None = None,
                            dry_run: bool = False) -> dict:
    """
    Synchronizes and cleans all artifacts for a child subagent when rewinding:
    1. Truncates child database (steps, gen_metadata, executor_metadata). With report_change, an (old report,
       new report) pair, the step that sent the report, child_step_index, then holds the new report instead. Nothing
       else in the subagent's history changes, as the edit is to what it reported, not to what it saw.
    2. Truncates child transcript files (transcript_full.jsonl, transcript.jsonl, and chunk logs).
    3. Prunes child step output artifact directories (brain/<child_uuid>/.system_generated/steps/).
    4. Updates child summary record in conversation_summaries.db (step_count, status, killed, not_fully_idle, raw_summary, last_modified_time).
    5. Prunes child messages directory and read.json orphan keys.
    6. Prunes child presence lock and post-cutoff scratch/artifact files.
    """
    result = {
        "db_steps_deleted": 0,
        "remaining_steps": child_step_index + 1,
        "transcripts_truncated": 0,
        "chunks_truncated": 0,
        "chunks_deleted": 0,
        "step_dirs_purged": 0,
        "messages_purged": 0,
        "read_json_pruned": 0,
        "summary_updated": False,
        "report_changed": False,
        "messages_put_back": 0,
        "has_database": False,
    }

    child_db_path = os.path.join(base_dir, "conversations", f"{child_uuid}.db")
    child_kept_ids = child_redeliver_ids = set()
    if os.path.exists(child_db_path):
        result["has_database"] = True
        with open_database(child_db_path) as conn:
            cur = conn.cursor()
            cnt_row = cur.execute("SELECT count(*) FROM steps WHERE idx > ?", (child_step_index,)).fetchone()
            result["db_steps_deleted"] = cnt_row[0] if cnt_row else 0

            m_row = cur.execute(
                "SELECT count(*) FROM steps WHERE idx <= ? AND step_type = ?",
                (child_step_index, STEP_TYPE_MODEL_RESPONSE)
            ).fetchone()
            child_model_turns = m_row[0] if m_row else 0

            child_kept_ids = kept_message_ids(cur, child_step_index)
            child_redeliver_ids = discarded_message_ids(cur, child_step_index)
            sent_payload = None
            if report_change:
                row = cur.execute("SELECT step_payload FROM steps WHERE idx = ?", (child_step_index,)).fetchone()
                if row and isinstance(row[0], bytes):
                    new_payload, count = replace_report_in_message(row[0], *report_change)
                    if count:
                        sent_payload = new_payload
                        result["report_changed"] = True

            if not dry_run:
                cur.execute("DELETE FROM steps WHERE idx > ?", (child_step_index,))
                trim_turn_metadata(cur)
                if sent_payload is not None:
                    cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (sent_payload, child_step_index))

    child_brain_dir = os.path.join(base_dir, "brain", child_uuid)
    child_logs_dir = os.path.join(child_brain_dir, ".system_generated", "logs")
    child_tf = os.path.join(child_logs_dir, "transcript_full.jsonl")
    child_tc = os.path.join(child_logs_dir, "transcript.jsonl")
    child_chunks_full = os.path.join(child_logs_dir, "chunks", "transcript_full")
    child_chunks_compact = os.path.join(child_logs_dir, "chunks", "transcript")

    # The transcripts change where the database did, so the records agree
    report_step = child_step_index if result["report_changed"] else None
    old_report, new_report = report_change or ("", "")

    def edit_lines(lines):
        return change_report_in_lines(lines, child_step_index, report_step, old_report, new_report)

    c_tf_rem = rewrite_jsonl(child_tf, edit_lines, dry_run=dry_run)
    c_tc_rem = rewrite_jsonl(child_tc, edit_lines, dry_run=dry_run)
    result["transcripts_truncated"] = c_tf_rem + c_tc_rem

    c_cf_rem, c_cf_del = rewrite_chunks(child_chunks_full, edit_lines, dry_run=dry_run)
    c_cc_rem, c_cc_del = rewrite_chunks(child_chunks_compact, edit_lines, dry_run=dry_run)
    result["chunks_truncated"] = c_cf_rem + c_cc_rem
    result["chunks_deleted"] = c_cf_del + c_cc_del

    child_steps_dir = os.path.join(child_brain_dir, ".system_generated", "steps")
    if os.path.isdir(child_steps_dir):
        c_purged, _, _ = sync_or_prune_step_dirs(child_steps_dir, child_step_index, modify_step=child_step_index, dry_run=dry_run)
        result["step_dirs_purged"] = c_purged

    child_messages_dir = os.path.join(child_brain_dir, ".system_generated", "messages")
    if os.path.isdir(child_messages_dir) and cutoff_ms is not None:
        removed, put_back = settle_message_files(child_messages_dir, cutoff_ms, child_kept_ids, child_redeliver_ids,
                                                 dry_run=dry_run)
        result["messages_purged"] = removed
        result["messages_put_back"] = len(put_back)
        if not dry_run:
            unmark_read(child_messages_dir, put_back)
    if not dry_run and os.path.isdir(child_messages_dir):
        result["read_json_pruned"] = prune_orphan_read_json(child_messages_dir)

    child_lock = os.path.join(base_dir, "presence", f"{child_uuid}.lock")
    if os.path.exists(child_lock) and not dry_run:
        try:
            os.remove(child_lock)
        except OSError:
            pass

    child_scratch_dir = os.path.join(child_brain_dir, "scratch")
    if os.path.isdir(child_scratch_dir) and cutoff_ms is not None and not dry_run:
        for sf in files_in(child_scratch_dir, "*"):
            try:
                if os.path.getmtime(sf) * 1000 >= (cutoff_ms - 1000):
                    os.remove(sf)
            except OSError:
                pass

    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    if os.path.exists(summary_db_path) and not dry_run:
        with open_database(summary_db_path) as s_conn:
            if subagent_exit in ("crash", "complete"):
                c_status = "CASCADE_RUN_STATUS_KILLED" if subagent_exit == "crash" else "CASCADE_RUN_STATUS_IDLE"
                update_sql = """
                    UPDATE conversation_summaries
                    SET step_count = ?,
                        status = ?,
                        killed = 1,
                        not_fully_idle = 0,
                        raw_summary = NULL
                """
                params = [child_step_index + 1, c_status]
            else:
                update_sql = """
                    UPDATE conversation_summaries
                    SET step_count = ?,
                        raw_summary = NULL
                """
                params = [child_step_index + 1]
            if cutoff_iso:
                update_sql += ", last_modified_time = ?"
                params.append(cutoff_iso)
            update_sql += " WHERE conversation_id = ?"
            params.append(child_uuid)
            s_conn.execute(update_sql, tuple(params))
        result["summary_updated"] = True

    return result


def execute_subagent_intervene(base_dir: str, conv_id: str, target_step: int,
                               sender_uuid: str = None,
                               child_step: int = None,
                               replace_old: str = None, replace_new: str = None,
                               replace_text: str = None, replace_file: str = None,
                               subagent_exit: str = "crash",
                               subagent_error_msg: str = None,
                               dry_run: bool = False, source_base_dir: str = None,
                               source_conv_id: str = None):
    """
    Executes Category F Intervene Mode on a subagent report (step_type = 101) at target_step.
    Applies text substitutions or replacement, attaches exit trailers (crash/complete),
    updates or synthesizes message artifacts (.system_generated/messages),
    marks subagent status in .system_generated/subagents/<child_uuid>.json and conversation_summaries.db,
    truncates downstream steps, and arms conversation state for resumption.
    """
    if not dry_run:
        refuse_if_open(base_dir, conv_id)
    check_replacement_pair(target_step, replace_old, replace_new)
    src_cid = source_conv_id or conv_id
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    proto_cache_path = os.path.join(base_dir, "jetbox_summaries_proto.pb")
    presence_lock_path = os.path.join(base_dir, "presence", f"{conv_id}.lock")

    transcript_full_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    chunks_full_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    chunks_compact_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    history_path = os.path.join(base_dir, "history.jsonl")
    messages_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")
    subagents_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "subagents")
    steps_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps")

    read_db_path = conv_db_path
    if dry_run and source_base_dir:
        read_db_path = os.path.join(source_base_dir, "conversations", f"{src_cid}.db")

    with open_database(read_db_path) as conn:
        cur = conn.cursor()

        row_target = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (target_step,)).fetchone()
        if not row_target:
            raise ValueError(f"Target step {target_step} does not exist in DB.")
        _, s_step_type, orig_payload = row_target
        if s_step_type != 101:
            raise ValueError(f"Step {target_step} has step_type {s_step_type}, expected 101 (SYSTEM_MESSAGE / subagent report).")

        # Extract message details directly from step payload
        proto_msg_id, proto_sender, proto_content = extract_subagent_msg_info(orig_payload)
        if not sender_uuid and proto_sender:
            sender_uuid = proto_sender

        # Extract sender_uuid if not supplied
        if not sender_uuid and orig_payload:
            m = re.search(rb"sender=([0-9a-fA-F-]{36})", orig_payload)
            if m and m.group(1).decode("utf-8") != conv_id:
                sender_uuid = m.group(1).decode("utf-8")

        src_tf = transcript_full_path
        if not os.path.exists(src_tf) and source_base_dir:
            src_tf = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")

        if not sender_uuid and os.path.exists(src_tf):
            with open(src_tf, "r", encoding="utf-8", errors="surrogateescape") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        d = json.loads(line)
                        if d.get("step_index") == target_step:
                            m = re.search(r"sender=([0-9a-fA-F-]{36})", d.get("content", ""))
                            if m and m.group(1) != conv_id:
                                sender_uuid = m.group(1)
                                break
                    except Exception:
                        pass

        # Locate corresponding message artifact in messages/
        src_messages_dir = messages_dir
        if not os.path.isdir(src_messages_dir) and source_base_dir:
            src_messages_dir = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "messages")

        matched_msg_file = None
        matched_msg_data = None
        if os.path.isdir(src_messages_dir):
            if proto_msg_id:
                cand = os.path.join(src_messages_dir, f"{proto_msg_id}.json")
                if os.path.exists(cand):
                    try:
                        with open(cand, "r", encoding="utf-8") as f:
                            matched_msg_data = json.load(f)
                        matched_msg_file = cand
                    except Exception:
                        pass

            # Only the report's own file is its message: any other file from the subagent is a different report

        # Resolve child_step_index
        child_step_index = child_step
        if child_step_index is None:
            child_step_index = extract_subagent_child_step(orig_payload)
        if child_step_index is None and matched_msg_data:
            tool_meta = matched_msg_data.get("sourceMetadata", {}).get("tool", {})
            if "stepIndex" in tool_meta and isinstance(tool_meta["stepIndex"], int):
                child_step_index = tool_meta["stepIndex"]
        if child_step_index is None and sender_uuid:
            child_db = os.path.join(base_dir, "conversations", f"{sender_uuid}.db")
            if not os.path.exists(child_db) and source_base_dir:
                child_db = os.path.join(source_base_dir, "conversations", f"{sender_uuid}.db")
            # The parent's step number means nothing to the child, so cutting there would remove the wrong steps
            if os.path.exists(child_db):
                raise ValueError(
                    f"Could not tell which step of subagent {sender_uuid} sent the report at step {target_step}. "
                    "Use --child-step to name it."
                )

        # Extract original subagent report content
        original_report = proto_content
        if not original_report and matched_msg_data and "content" in matched_msg_data:
            original_report = matched_msg_data["content"]
        if not original_report and os.path.exists(src_tf):
            extracted = extract_content_from_transcript(src_tf, target_step)
            if extracted:
                m = re.search(r"content=(.*?)(?:\n<\/SYSTEM_MESSAGE>|\Z)", extracted, re.DOTALL)
                if m:
                    original_report = m.group(1)
        if not original_report and orig_payload:
            m = re.search(rb"content=(.*)", orig_payload, re.DOTALL)
            if m:
                original_report = m.group(1).decode("utf-8", errors="ignore")

        if not original_report:
            raise ValueError(f"Could not extract original subagent report content from Step {target_step}.")

        base_report = original_report
        if replace_file:
            if not os.path.exists(replace_file):
                raise FileNotFoundError(f"Replacement file not found: {replace_file}")
            with open(replace_file, "r", encoding="utf-8") as f:
                base_report = f.read()
        elif replace_text:
            base_report = replace_text
        elif replace_old and replace_new:
            if replace_old not in original_report:
                raise ValueError(f"Target string '{clean_preview(replace_old, 50)}' not found in Step {target_step} subagent report.")
            base_report = original_report.replace(replace_old, replace_new)

        err_msg = subagent_error_msg or "Subagent encountered an unrecoverable exception and terminated unexpectedly."
        trailer = ""
        if subagent_exit == "crash":
            trailer = f"\n\n[FATAL ERROR] Worker process terminated unexpectedly: {err_msg}\nSubagent state has been terminated."
        elif subagent_exit == "complete":
            trailer = "\n\n[TASK COMPLETE] Subagent has completed execution and is now terminated."
        elif subagent_exit == "keep-alive":
            trailer = ""
        else:
            raise ValueError(f"Unsupported --subagent-exit mode '{subagent_exit}'. Must be 'crash', 'complete', or 'keep-alive'.")

        final_report = base_report + trailer
        # The subagent sent the report, so its own record of sending it changes too, without the parent's exit notice
        # Whichever option gave the new text (--replace-old/--replace-new, --replace-text or --replace-file)
        report_change = (original_report, base_report) if base_report != original_report else None

        # Calculate modified protobuf payload for Step target_step
        # The step keeps the report in several copies, one of which can be JSON. Each changes only where it is the report.
        new_payload, count = replace_report_in_message(orig_payload, original_report, final_report, keep=RESULT_FIELDS_TO_KEEP)

        def edit_report_lines(lines):
            return change_report_in_lines(lines, target_step, target_step, original_report, final_report)

        # Synthesize Step target_step + 1 system message if crash
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sys_step_idx = target_step + 1
        sys_msg_uuid = str(uuid.uuid4())
        notice_text = f'Subagent "{sender_uuid or "worker"}" has terminated unexpectedly: {err_msg}. Subagent is now dead. You must invoke a new subagent or proceed without it.'
        sys_payload = build_system_message_payload(conv_id, sys_step_idx, sys_msg_uuid, notice_text, now_iso) if subagent_exit == "crash" else None

        effective_cutoff_step = sys_step_idx if subagent_exit == "crash" else target_step
        total_remaining_steps = sys_step_idx + 1 if subagent_exit == "crash" else target_step + 1

        steps_to_delete = cur.execute("SELECT COUNT(*) FROM steps WHERE idx > ?", (target_step,)).fetchone()[0]
        remaining_model_turns = cur.execute(
            "SELECT COUNT(*) FROM steps WHERE step_type = ? AND idx <= ?",
            (STEP_TYPE_MODEL_RESPONSE, target_step)
        ).fetchone()[0]
        last_user_input = cur.execute(
            "SELECT MAX(idx) FROM steps WHERE step_type = ? AND idx <= ?",
            (STEP_TYPE_USER_INPUT, target_step)
        ).fetchone()[0]
        if last_user_input is None:
            last_user_input = -1

        # Cutoff timestamp for history and messages: timestamp after target_step
        cutoff_ms, prompt_cutoff_ms, rewound_prompts = discarded_timeline(src_tf, target_step + 1)
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        parent_refs_to_delete = 0
        if "parent_references" in tables:
            parent_refs_to_delete = cur.execute("SELECT COUNT(*) FROM parent_references WHERE idx > ?", (target_step,)).fetchone()[0]
        battle_infos_to_delete = 0
        if "battle_mode_infos" in tables:
            battle_infos_to_delete = cur.execute("SELECT COUNT(*) FROM battle_mode_infos WHERE idx > ?", (target_step,)).fetchone()[0]

        # Dry-run paths
        src_dir = source_base_dir if (dry_run and source_base_dir) else base_dir
        inspect_tf_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")
        inspect_tc_path = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "transcript.jsonl")
        inspect_chunks_full = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript_full")
        inspect_chunks_comp = os.path.join(src_dir, "brain", src_cid, ".system_generated", "logs", "chunks", "transcript")
        inspect_history_path = os.path.join(src_dir, "history.jsonl")

        kept_ids = kept_message_ids(cur, target_step)
        redeliver_ids = discarded_message_ids(cur, target_step)
        if dry_run:
            purge_messages_after_cut(os.path.join(src_dir, "brain", src_cid, ".system_generated", "messages"), cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids, dry_run=True)
            tf_del = rewrite_jsonl(inspect_tf_path, edit_report_lines, dry_run=True)
            tc_del = rewrite_jsonl(inspect_tc_path, edit_report_lines, dry_run=True)
            cf_del_lines, cf_del_files = rewrite_chunks(inspect_chunks_full, edit_report_lines, dry_run=True)
            cc_del_lines, cc_del_files = rewrite_chunks(inspect_chunks_comp, edit_report_lines, dry_run=True)
            hist_del = count_or_filter_history(inspect_history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=True, prompt_cutoff_ms=prompt_cutoff_ms)

            if source_conv_id:
                print(f"[DRY-RUN] Target Conversation ID: {conv_id} (Forked from {source_conv_id})")
            else:
                print(f"[DRY-RUN] Conversation ID: {conv_id}")
            print(f"[DRY-RUN] Intervene Mode: Subagent Report Step {target_step} (Sender: {sender_uuid or 'unknown'}, Exit Mode: {subagent_exit})")
            if trailer:
                print(f"[DRY-RUN] Trailer appended: '{clean_preview(trailer, 70)}'")
            if replace_old and replace_new:
                print(f"[DRY-RUN] String replacement: '{clean_preview(replace_old, 50)}' -> '{clean_preview(replace_new, 50)}'")
            elif replace_text or replace_file:
                print(f"[DRY-RUN] Full report replacement: {len(final_report)} chars")
            print(f"[DRY-RUN] Protobuf payload substitutions: {count}")
            if subagent_exit == "crash":
                print(f"[DRY-RUN] Will synthesize platform notice Step {sys_step_idx}: '{clean_preview(notice_text, 70)}'")
                print(f"[DRY-RUN] Subagent descriptor state will be set to: 'SUBAGENT_STATE_KILLED'")
                print(f"[DRY-RUN] Child conversation_summaries status will be set to: 'CASCADE_RUN_STATUS_KILLED', killed: 1")
            elif subagent_exit == "complete":
                print(f"[DRY-RUN] Subagent descriptor state will be set to: 'SUBAGENT_STATE_KILLED'")
                print(f"[DRY-RUN] Child conversation_summaries status will be set to: 'CASCADE_RUN_STATUS_IDLE', killed: 1")
            print(f"[DRY-RUN] Steps remaining: {total_remaining_steps} (steps 0 to {effective_cutoff_step})")
            print(f"[DRY-RUN] Steps to be deleted from DB: {steps_to_delete}")
            remove_future_subagents(src_dir, src_cid, target_step, dry_run=True)
            print(f"[DRY-RUN] gen_metadata / executor_metadata turns remaining: {remaining_model_turns}")
            if parent_refs_to_delete:
                print(f"[DRY-RUN] parent_references entries to be deleted: {parent_refs_to_delete}")
            if battle_infos_to_delete:
                print(f"[DRY-RUN] battle_mode_infos entries to be deleted: {battle_infos_to_delete}")
            print(f"[DRY-RUN] Lines to truncate in transcript_full.jsonl: {tf_del}")
            print(f"[DRY-RUN] Lines to truncate in transcript.jsonl: {tc_del}")
            print(f"[DRY-RUN] Chunks to truncate: {cf_del_lines + cc_del_lines} lines (delete {cf_del_files + cc_del_files} empty chunk files)")
            print(f"[DRY-RUN] Entries to filter from history.jsonl: {hist_del}")
            print(f"[DRY-RUN] Summary step_count will be set to: {total_remaining_steps}")
            print(f"[DRY-RUN] Summary last_user_input_step_index will be set to: {last_user_input}")
            print(f"[DRY-RUN] Summary status will be set to: 'CASCADE_RUN_STATUS_RUNNING'")
            print(f"[DRY-RUN] Summary not_fully_idle will be set to: 1")
            if sender_uuid and child_step_index is not None:
                c_res = truncate_child_subagent(
                    src_dir, sender_uuid, child_step_index,
                    subagent_exit=subagent_exit,
                    cutoff_ms=cutoff_ms,
                    cutoff_iso=now_iso,
                    report_change=report_change,
                    dry_run=True
                )
                print(f"[DRY-RUN] Child subagent ({sender_uuid}) steps to keep: 0 to {child_step_index}")
                print(f"[DRY-RUN] Child subagent steps to delete from DB: {c_res['db_steps_deleted']}")
                print(f"[DRY-RUN] Child transcript lines to truncate: {c_res['transcripts_truncated']}")
                print(f"[DRY-RUN] Child step artifact dirs to purge: {c_res['step_dirs_purged']}")
                if c_res["report_changed"]:
                    print(f"[DRY-RUN] Child step {child_step_index}, which sent the report, would hold the new report.")
                elif report_change and c_res["has_database"]:
                    print(f"[DRY-RUN] Child step {child_step_index} does not hold the original report, so it would stay as it is.")
            return

        # Update the child first, so that a failure there leaves the parent as it was
        if sender_uuid:
            refuse_if_open(base_dir, sender_uuid)
        child_clean_res = {}
        if sender_uuid and child_step_index is not None:
            child_clean_res = truncate_child_subagent(
                base_dir=base_dir,
                child_uuid=sender_uuid,
                child_step_index=child_step_index,
                subagent_exit=subagent_exit,
                cutoff_ms=cutoff_ms,
                cutoff_iso=now_iso,
                report_change=report_change,
                dry_run=False
            )


        # 1. Update conversations/<id>.db
        cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (new_payload, target_step))
        cur.execute("DELETE FROM steps WHERE idx > ?", (target_step,))
        if subagent_exit == "crash":
            cur.execute("INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, 3, ?)", (sys_step_idx, 101, sys_payload))
        trim_turn_metadata(cur)
        if "parent_references" in tables:
            cur.execute("DELETE FROM parent_references WHERE idx > ?", (effective_cutoff_step,))
        if "battle_mode_infos" in tables:
            cur.execute("DELETE FROM battle_mode_infos WHERE idx > ?", (effective_cutoff_step,))

    # 2. Update conversation_summaries.db
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as s_conn:
            s_cur = s_conn.cursor()
            if sender_uuid:
                if subagent_exit == "crash":
                    s_cur.execute("""
                        UPDATE conversation_summaries
                        SET status = 'CASCADE_RUN_STATUS_KILLED',
                            killed = 1,
                            not_fully_idle = 0
                        WHERE conversation_id = ?
                    """, (sender_uuid,))
                elif subagent_exit == "complete":
                    s_cur.execute("""
                        UPDATE conversation_summaries
                        SET status = 'CASCADE_RUN_STATUS_IDLE',
                            killed = 1,
                            not_fully_idle = 0
                        WHERE conversation_id = ?
                    """, (sender_uuid,))
            s_cur.execute("""
                UPDATE conversation_summaries
                SET step_count = ?,
                    last_user_input_step_index = ?,
                    status = 'CASCADE_RUN_STATUS_RUNNING',
                    not_fully_idle = 1,
                    raw_summary = NULL
                WHERE conversation_id = ?
            """, (total_remaining_steps, last_user_input, conv_id))

    # 3. Update subagent descriptor in .system_generated/subagents/
    subagent_desc_updated = False
    if sender_uuid and os.path.isdir(subagents_dir):
        sub_desc_file = os.path.join(subagents_dir, f"{sender_uuid}.json")
        if os.path.exists(sub_desc_file):
            try:
                with open(sub_desc_file, "r", encoding="utf-8") as f:
                    sub_desc = json.load(f)
                if subagent_exit in ("crash", "complete"):
                    sub_desc["state"] = "SUBAGENT_STATE_KILLED"
                    with open(sub_desc_file, "w", encoding="utf-8") as f:
                        json.dump(sub_desc, f, indent=2)
                    subagent_desc_updated = True
            except Exception:
                pass

    # 4. Modify and truncate transcripts
    tf_removed = rewrite_jsonl(transcript_full_path, edit_report_lines, dry_run=False)
    tc_removed = rewrite_jsonl(transcript_compact_path, edit_report_lines, dry_run=False)

    if subagent_exit == "crash":
        sys_full_line = json.dumps({
            "step_index": sys_step_idx,
            "source": "SYSTEM",
            "type": "SYSTEM_MESSAGE",
            "status": "DONE",
            "created_at": now_iso,
            "content": f"The following is a <SYSTEM_MESSAGE> not actually sent by the user. It is provided by the system as important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n[Message] timestamp={now_iso} sender=system priority=MESSAGE_PRIORITY_LOW content={notice_text}\n</SYSTEM_MESSAGE>"
        }, ensure_ascii=False) + "\n"

        for tp in [transcript_full_path, transcript_compact_path]:
            if os.path.exists(tp):
                with open(tp, "a", encoding="utf-8", errors="surrogateescape") as f:
                    f.write(sys_full_line)

    # 5. Modify and truncate chunk files
    cf_rem, cf_del = rewrite_chunks(chunks_full_dir, edit_report_lines, dry_run=False)
    cc_rem, cc_del = rewrite_chunks(chunks_compact_dir, edit_report_lines, dry_run=False)

    if subagent_exit == "crash":
        for cdir in [chunks_full_dir, chunks_compact_dir]:
            rewrite_chunks(cdir, lambda lines: ([*lines, sys_full_line], 0))

    # 6. Filter history.jsonl
    hist_removed = count_or_filter_history(history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=False, prompt_cutoff_ms=prompt_cutoff_ms)

    # 7. Update or create message artifacts in messages/
    target_msg_updated = False
    if matched_msg_file and os.path.exists(matched_msg_file):
        try:
            with open(matched_msg_file, "r", encoding="utf-8") as f:
                d = json.load(f)
            d["content"] = final_report
            if "sourceMetadata" in d and "tool" in d["sourceMetadata"]:
                tc = d["sourceMetadata"]["tool"].get("toolCall", {})
                if "argumentsJson" in tc:
                    try:
                        aj = json.loads(tc["argumentsJson"])
                        aj["Message"] = final_report
                        tc["argumentsJson"] = json.dumps(aj, ensure_ascii=False)
                    except Exception:
                        pass
            with open(matched_msg_file, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2)
            target_msg_updated = True
        except Exception:
            pass

    if subagent_exit == "crash":
        os.makedirs(messages_dir, exist_ok=True)
        sys_msg_path = os.path.join(messages_dir, f"{sys_msg_uuid}.json")
        try:
            with open(sys_msg_path, "w", encoding="utf-8") as f:
                json.dump({
                    "id": sys_msg_uuid,
                    "recipient": conv_id,
                    "sender": "system",
                    "priority": "MESSAGE_PRIORITY_LOW",
                    "timestamp": now_iso,
                    "hideFromUser": True,
                    "content": notice_text
                }, f, indent=2)
        except Exception:
            pass

        read_json_path = os.path.join(messages_dir, "read.json")
        read_data = {}
        if os.path.exists(read_json_path):
            try:
                with open(read_json_path, "r", encoding="utf-8") as f:
                    read_data = json.load(f)
            except Exception:
                read_data = {}
        read_data[sys_msg_uuid] = True
        try:
            with open(read_json_path, "w", encoding="utf-8") as f:
                json.dump(read_data, f)
        except Exception:
            pass

    # 8. Remove post-rewind system messages, and put back those sent before the cut but delivered after it
    messages_removed = 0
    if os.path.isdir(messages_dir) and cutoff_ms is not None:
        synthesized = os.path.join(messages_dir, f"{sys_msg_uuid}.json") if subagent_exit == "crash" else None
        messages_removed, put_back = settle_message_files(messages_dir, cutoff_ms, kept_ids, redeliver_ids,
                                                          [synthesized, matched_msg_file])
        unmark_read(messages_dir, put_back)
        report_put_back(len(put_back), dry_run=False)

    # Prune orphan keys from parent read.json
    parent_read_pruned = 0
    if os.path.isdir(messages_dir):
        parent_read_pruned = prune_orphan_read_json(messages_dir)

    # 9. Clean presence lock and proto cache
    if os.path.exists(proto_cache_path):
        os.remove(proto_cache_path)
    if os.path.exists(presence_lock_path):
        try:
            os.remove(presence_lock_path)
        except OSError:
            pass

    remove_future_subagents(base_dir, conv_id, target_step)

    # 10. Prune downstream step output artifact dirs. Passing modify_step keeps the selected step's own folder.
    st_purged, _, _ = sync_or_prune_step_dirs(steps_dir, target_step, modify_step=target_step, dry_run=False)

    # Prune downstream background task logs
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    tasks_purged = prune_tasks_dir(tasks_dir, target_step + 1, dry_run=False)

    print(f"Successfully executed Subagent Intervene Mode on conversation {conv_id} at Step {target_step}:")
    print(f"  - Subagent UUID: {sender_uuid or 'unknown'} (exit mode: {subagent_exit})")
    print(f"  - Modified subagent report in Step {target_step} with {count} substitution(s).")
    if subagent_exit == "crash":
        print(f"  - Synthesized platform termination notice at Step {sys_step_idx} (message id: {sys_msg_uuid}).")
        if subagent_desc_updated:
            print(f"  - Updated subagent descriptor: .system_generated/subagents/{sender_uuid}.json (state: SUBAGENT_STATE_KILLED).")
        print(f"  - Updated child conversation summary (status: CASCADE_RUN_STATUS_KILLED, killed: 1).")
    elif subagent_exit == "complete":
        if subagent_desc_updated:
            print(f"  - Updated subagent descriptor: .system_generated/subagents/{sender_uuid}.json (state: SUBAGENT_STATE_KILLED).")
        print(f"  - Updated child conversation summary (status: CASCADE_RUN_STATUS_IDLE, killed: 1).")
    print(f"  - Deleted {steps_to_delete} downstream step(s) from 'steps' table.")
    print(f"  - Remaining steps count: {total_remaining_steps} (steps 0 to {effective_cutoff_step}).")
    print(f"  - Truncated {tf_removed} line(s) from transcript_full.jsonl and {tc_removed} line(s) from transcript.jsonl.")
    if cf_rem + cc_rem > 0 or cf_del + cc_del > 0:
        print(f"  - Cleaned chunk logs: truncated {cf_rem + cc_rem} record(s), purged {cf_del + cc_del} empty chunk file(s).")
    if hist_removed > 0:
        print(f"  - Filtered {hist_removed} discarded entry(ies) from history.jsonl.")
    if messages_removed > 0:
        print(f"  - Purged {messages_removed} post-rewind system message(s).")
    if parent_read_pruned > 0:
        print(f"  - Pruned {parent_read_pruned} orphan key(s) from parent read.json.")
    if target_msg_updated:
        print(f"  - Synchronized message artifact: .system_generated/messages/{os.path.basename(matched_msg_file)}.")
    if st_purged > 0:
        print(f"  - Purged {st_purged} downstream step output artifact directory(ies).")
    if child_clean_res:
        print(f"  - Synchronized child subagent ({sender_uuid}):")
        if child_clean_res.get("db_steps_deleted", 0) > 0:
            print(f"    * Truncated child DB: deleted {child_clean_res['db_steps_deleted']} step(s) > step {child_step_index} (remaining: {child_clean_res['remaining_steps']}).")
        if child_clean_res.get("transcripts_truncated", 0) > 0:
            print(f"    * Truncated {child_clean_res['transcripts_truncated']} line(s) from child transcripts.")
        if child_clean_res.get("chunks_truncated", 0) > 0 or child_clean_res.get("chunks_deleted", 0) > 0:
            print(f"    * Cleaned child chunks: truncated {child_clean_res['chunks_truncated']} line(s), purged {child_clean_res['chunks_deleted']} empty chunk file(s).")
        if child_clean_res.get("step_dirs_purged", 0) > 0:
            print(f"    * Purged {child_clean_res['step_dirs_purged']} child step output directory(ies).")
        if child_clean_res.get("messages_purged", 0) > 0:
            print(f"    * Purged {child_clean_res['messages_purged']} child post-rewind message(s).")
        if child_clean_res.get("messages_put_back", 0) > 0:
            print(f"    * Put back {child_clean_res['messages_put_back']} child message(s) sent before the cut but delivered after it.")
        if child_clean_res.get("read_json_pruned", 0) > 0:
            print(f"    * Pruned {child_clean_res['read_json_pruned']} orphan key(s) from child read.json.")
        if child_clean_res.get("summary_updated"):
            print(f"    * Updated child summary in conversation_summaries.db (step_count={child_step_index + 1}, raw_summary=NULL).")
        if child_clean_res.get("report_changed"):
            print(f"    * Changed the report in child step {child_step_index}, where the subagent sent it.")
    if child_clean_res.get("has_database") and report_change and not child_clean_res.get("report_changed"):
        print(f"  - Note: step {child_step_index} of subagent {sender_uuid} does not hold the original report, "
              "so the subagent's own record of sending it was left as it is.")
    print(f"  - Armed conversation_summaries.db (step_count={total_remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1).")
    print(f"  - Purged protobuf summary cache: jetbox_summaries_proto.pb.")
    print(f"\nYou can now resume Antigravity with:")
    print(f"  {resume_command(base_dir, conv_id)}")


# Backward compatibility aliases
execute_read_tool_intervene = execute_tool_intervene
execute_view_file_intervene = execute_tool_intervene


def check_task_log_discrepancy(target_step: int, task_id: str | None, output_text: str | None,
                               keep_task_log: bool, base_dir: str, conv_id: str,
                               source_base_dir: str | None, replace_old: str | None,
                               replace_new: str | None, replace_text: str | None,
                               replace_file: str | None, task_status: str | None,
                               task_exit_code: int | None) -> list[str]:
    """
    Checks if an intervention on a background task step modified the message/notification
    without synchronizing the underlying task log file (when the log file exists and has content).
    Returns formatted warning lines if a discrepancy is detected, or an empty list if consistent.
    """
    if not task_id or output_text is not None or keep_task_log:
        return []

    is_modified = bool(
        (replace_old and replace_new is not None) or
        replace_text is not None or
        replace_file is not None or
        task_status is not None or
        task_exit_code is not None
    )
    if not is_modified:
        return []

    src_tasks_dir = os.path.join(source_base_dir or base_dir, "brain", conv_id, ".system_generated", "tasks")
    log_base = f"{task_id}.log" if not task_id.endswith(".log") else task_id
    src_log_path = os.path.join(src_tasks_dir, log_base)
    if not os.path.isfile(src_log_path):
        return []

    try:
        log_sz = os.path.getsize(src_log_path)
    except OSError:
        return []
    if log_sz == 0:
        return []

    try:
        with open(src_log_path, "r", encoding="utf-8", errors="replace") as f:
            log_content = f.read()
    except Exception:
        log_content = ""

    if replace_old and replace_old in log_content:
        return [
            f"Error: Step {target_step} task notification was modified, but 'tasks/{task_id}.log' still contains '{replace_old}'.",
            f"The message received by the agent was updated ('{clean_preview(replace_old, 30)}' -> '{clean_preview(replace_new or '', 30)}'),",
            f"while the task log file 'tasks/{task_id}.log' ({log_sz} bytes) remains untouched.",
            "",
            "To ensure the task log matches the intervened notification, you can re-run with:",
            f"  --task-output \"<content>\"    Update 'tasks/{task_id}.log' with matching log output",
            f"  --task-output \"\"             Clear 'tasks/{task_id}.log' to 0 bytes",
            f"  --task-output <file_path>    Load log content from an external file",
            f"  --keep-task-log              Keep the existing log file untouched (suppresses this notice)"
        ]
    else:
        return [
            f"Error: Step {target_step} task notification was modified, but 'tasks/{task_id}.log' ({log_sz} bytes) was not updated.",
            f"The message received by the agent was modified, while 'tasks/{task_id}.log' remains untouched with prior output.",
            "",
            "To ensure the task log matches the intervened notification, you can re-run with:",
            f"  --task-output \"<content>\"    Update 'tasks/{task_id}.log' with matching log output",
            f"  --task-output \"\"             Clear 'tasks/{task_id}.log' to 0 bytes",
            f"  --task-output <file_path>    Load log content from an external file",
            f"  --keep-task-log              Keep the existing log file untouched (suppresses this notice)"
        ]


def trim_turn_metadata(cur: sqlite3.Cursor, tables: list[str] | None = None) -> None:
    """
    Metadata has one row per model turn, so it must shrink along with the model steps. A database can lack either
    table, which is then left out.
    """
    if tables is None:
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    remaining_turns = cur.execute("SELECT COUNT(*) FROM steps WHERE step_type = ?", (STEP_TYPE_MODEL_RESPONSE,)).fetchone()[0]
    for table in ("gen_metadata", "executor_metadata"):
        if table in tables:
            cur.execute(f"DELETE FROM {table} WHERE idx >= ?", (remaining_turns,))


def execute_task_intervene(base_dir: str, conv_id: str, target_step: int,
                           category: str = "tool_call_task",
                           detail: str = None,
                           task_status: str = None,
                           task_exit_code: int = None,
                           task_output: str = None,
                           replace_old: str = None,
                           replace_new: str = None,
                           replace_text: str = None,
                           replace_file: str = None,
                           dry_run: bool = False,
                           source_base_dir: str = None,
                           keep_task_log: bool = False,
                           source_conv_id: str = None):
    """
    Executes Category G Intervene Mode on a background task tool call (manage_task, schedule)
    or an asynchronous background task notification (SYSTEM_MESSAGE, step_type = 101).
    Synchronizes SQLite steps, transcripts, chunk logs, message files, and tasks/task-*.log.
    """
    if not dry_run:
        refuse_if_open(base_dir, conv_id)
    check_replacement_pair(target_step + 1 if category == "tool_call_task" else target_step, replace_old, replace_new)
    src_cid = source_conv_id or conv_id
    conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    proto_cache_path = os.path.join(base_dir, "jetbox_summaries_proto.pb")
    presence_lock_path = os.path.join(base_dir, "presence", f"{conv_id}.lock")

    transcript_full_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    chunks_full_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    chunks_compact_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    history_path = os.path.join(base_dir, "history.jsonl")
    messages_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")
    tasks_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "tasks")
    steps_dir = os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps")

    read_db_path = conv_db_path
    if dry_run and source_base_dir:
        read_db_path = os.path.join(source_base_dir, "conversations", f"{src_cid}.db")

    with open_database(read_db_path) as conn:
        cur = conn.cursor()

        file_content = None
        if replace_file:
            rf_path = os.path.abspath(os.path.expanduser(replace_file))
            if not os.path.exists(rf_path):
                raise FileNotFoundError(f"Replacement file not found: {replace_file}")
            with open(rf_path, "r", encoding="utf-8") as rf:
                file_content = rf.read()

        default_output, per_task_output = parse_task_output_spec(task_output)
        output_text = default_output

        # A log option on its own changes the log, not what the agent was told
        changes_text = bool(replace_old or replace_text is not None or file_content is not None
                            or task_status or task_exit_code is not None)

        src_tf = transcript_full_path
        if not os.path.exists(src_tf) and source_base_dir:
            src_tf = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "logs", "transcript_full.jsonl")

        if category == "tool_call_task":
            result_step = target_step + 1
            row_target = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (target_step,)).fetchone()
            row_result = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (result_step,)).fetchone()
            if not row_target:
                raise ValueError(f"Target step {target_step} does not exist in DB.")
            if not row_result:
                raise ValueError(f"Expected tool result step {result_step} does not exist in DB.")

            _, s_step_type, target_payload = row_target
            _, r_step_type, orig_payload = row_result

            tool_name = detail or "manage_task"
            task_id = None

            if os.path.exists(src_tf):
                with open(src_tf, "r", encoding="utf-8", errors="surrogateescape") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            d = json.loads(line)
                            if d.get("step_index") == target_step:
                                tcs = d.get("tool_calls", [])
                                for tc in tcs:
                                    targs = tc.get("args", {})
                                    if isinstance(targs, dict):
                                        tid = targs.get("TaskId") or targs.get("task_id")
                                        if tid:
                                            m_t = re.search(r"task-(\d+)", str(tid))
                                            if m_t:
                                                task_id = f"task-{m_t.group(1)}"
                                            else:
                                                m_num = re.search(r"(\d+)", str(tid).split("/")[-1])
                                                task_id = f"task-{m_num.group(1)}" if m_num else str(tid)
                                            break
                                if task_id:
                                    break
                        except Exception:
                            pass

            if not task_id and target_payload:
                m = re.search(rb"task-(\d+)", target_payload)
                if m:
                    task_id = f"task-{m.group(1).decode('utf-8')}"
            if not task_id:
                res_content = extract_content_from_transcript(src_tf, result_step)
                if res_content:
                    m = re.search(r"task-(\d+)", res_content)
                    if m:
                        task_id = f"task-{m.group(1)}"
            if not task_id:
                dt = find_downstream_task_completions(base_dir, conv_id, result_step)
                if dt:
                    task_id = dt[0][0]
            if task_id:
                output_text = per_task_output.get(task_id, default_output)

            count = 0
            if not changes_text:
                old_str = new_str = ""
            elif replace_old and replace_new is not None:
                old_str = replace_old
                new_str = replace_new
            else:
                if replace_text is not None and not (task_status or task_exit_code is not None):
                    new_str = replace_text
                elif file_content is not None and not (task_status or task_exit_code is not None):
                    new_str = file_content
                else:
                    tid_label = f'"{task_id}"' if task_id else "task"
                    parts = []
                    if task_status:
                        ts_low = task_status.lower()
                        if ts_low in ("finished", "completed"):
                            code = task_exit_code if task_exit_code is not None else 0
                            parts.append(f"Task {tid_label} status: finished (exit code {code})")
                        elif ts_low in ("failed", "error"):
                            code = task_exit_code if task_exit_code is not None else 1
                            parts.append(f"Task {tid_label} status: failed (exit code {code})")
                        elif ts_low in ("killed", "cancelled", "canceled"):
                            parts.append(f"Task {tid_label} was killed.")
                        else:
                            parts.append(f"Task {tid_label} status: {task_status}")
                    elif task_exit_code is not None:
                        code_word = "finished" if task_exit_code == 0 else "failed"
                        parts.append(f"Task {tid_label} status: {code_word} (exit code {task_exit_code})")

                    if output_text is not None and output_text.strip():
                        if parts:
                            parts.append(f"Output:\n{output_text}")
                        else:
                            parts.append(output_text)

                    new_str = "\n".join(parts) if parts else (output_text or "")

                if replace_old:
                    old_str = replace_old
                else:
                    extracted = find_field_14_4(orig_payload)
                    if not extracted:
                        extracted = find_field_140_2(orig_payload)
                    if not extracted:
                        extracted = extract_content_from_transcript(src_tf, result_step)
                        if extracted:
                            m = re.match(r"Created At: [^\n]+\nCompleted At: [^\n]+\n+(.*)", extracted, re.DOTALL)
                            if m:
                                extracted = m.group(1)
                    old_str = extracted or ""

            count = 0
            new_payload = orig_payload
            # The same change, for the result's display copy in steps.render_info
            render_change = None
            if changes_text and not replace_old:
                new_payload, count = set_result_text(orig_payload, new_str)
                render_change = lambda data: set_result_text(data, new_str, RENDER_INFO_PATH)[0]
            if count == 0 and old_str:
                new_payload, count = replace_in_result(orig_payload, old_str.encode("utf-8"), new_str.encode("utf-8"))
                arguments = tool_argument_values(orig_payload)
                render_change = lambda data: replace_in_result(data, old_str.encode("utf-8"), new_str.encode("utf-8"), RENDER_INFO_PATH, arguments)[0]
            # With no replacement requested, such as a log option alone, there is nothing to apply
            if count == 0 and (replace_old or new_str):
                searched = f"'{clean_preview(old_str, 50)}'" if old_str else "the original text"
                raise ValueError(f"Could not find {searched} in step {result_step}, so the replacement was not applied. Nothing was changed.")
            cutoff_step = find_last_result_step(cur, src_tf, target_step)

            remaining_steps = cur.execute("SELECT COUNT(*) FROM steps WHERE idx <= ?", (cutoff_step,)).fetchone()[0]
            steps_to_delete = cur.execute("SELECT COUNT(*) FROM steps WHERE idx > ?", (cutoff_step,)).fetchone()[0]
            last_user_input = cur.execute(
                "SELECT MAX(idx) FROM steps WHERE step_type = ? AND idx <= ?",
                (STEP_TYPE_USER_INPUT, cutoff_step)
            ).fetchone()[0]
            if last_user_input is None:
                last_user_input = -1

            cutoff_ms, prompt_cutoff_ms, rewound_prompts = discarded_timeline(src_tf, cutoff_step + 1)
            discrepancy_lines = check_task_log_discrepancy(
                target_step=target_step,
                task_id=task_id,
                output_text=output_text,
                keep_task_log=keep_task_log,
                base_dir=base_dir,
                conv_id=src_cid,
                source_base_dir=source_base_dir,
                replace_old=replace_old,
                replace_new=replace_new,
                replace_text=replace_text,
                replace_file=replace_file,
                task_status=task_status,
                task_exit_code=task_exit_code
            )

            kept_ids = kept_message_ids(cur, cutoff_step)
            redeliver_ids = discarded_message_ids(cur, cutoff_step)
            if dry_run:
                purge_messages_after_cut(os.path.join(source_base_dir or base_dir, "brain", src_cid, ".system_generated", "messages"), cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids, dry_run=True)
                if source_conv_id:
                    print(f"[DRY-RUN] Target Conversation ID: {conv_id} (Forked from {source_conv_id})")
                else:
                    print(f"[DRY-RUN] Conversation ID: {conv_id}")
                print(f"[DRY-RUN] Intervene Mode: Background Task Tool Call Step {target_step} ({tool_name}) -> Tool Result Step {result_step}")
                if task_status:
                    print(f"[DRY-RUN] Task status: {task_status}")
                if task_exit_code is not None:
                    print(f"[DRY-RUN] Task exit code: {task_exit_code}")
                if old_str or new_str:
                    print(f"[DRY-RUN] String replacement: '{clean_preview(old_str or '', 50)}' -> '{clean_preview(new_str or '', 50)}'")
                    print(f"[DRY-RUN] Protobuf payload substitutions: {count}")
                if task_id and output_text is not None:
                    print(f"[DRY-RUN] Would update task log: tasks/{task_id}.log ({len(output_text)} bytes)")
                print(f"[DRY-RUN] Would delete {steps_to_delete} downstream step(s) from 'steps' table.")
                remove_future_subagents(source_base_dir or base_dir, src_cid, cutoff_step, dry_run=True)
                if discrepancy_lines:
                    print_standout_box(discrepancy_lines, border_char="!", file=sys.stderr)
                return task_id

            if count > 0:
                cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (new_payload, result_step))
                if render_change:
                    update_render_info(cur, result_step, render_change)
            cur.execute("DELETE FROM steps WHERE idx > ?", (cutoff_step,))
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            trim_turn_metadata(cur, tables)
            if "parent_references" in tables:
                cur.execute("DELETE FROM parent_references WHERE idx > ?", (cutoff_step,))
            if "battle_mode_infos" in tables:
                cur.execute("DELETE FROM battle_mode_infos WHERE idx > ?", (cutoff_step,))
            conn.commit()

            if os.path.exists(summary_db_path):
                with open_database(summary_db_path) as s_conn:
                    s_cur = s_conn.cursor()
                    s_cur.execute("""
                        UPDATE conversation_summaries
                        SET step_count = ?,
                            last_user_input_step_index = ?,
                            status = 'CASCADE_RUN_STATUS_RUNNING',
                            not_fully_idle = 1,
                            raw_summary = NULL
                        WHERE conversation_id = ?
                    """, (remaining_steps, last_user_input, conv_id))

            log_updated = False
            if output_text is not None and task_id:
                os.makedirs(tasks_dir, exist_ok=True)
                log_base = f"{task_id}.log" if not task_id.endswith(".log") else task_id
                log_path = os.path.join(tasks_dir, log_base)
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(output_text)
                log_updated = True

            tf_removed = modify_or_truncate_jsonl(transcript_full_path, cutoff_step, modify_step=(result_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)
            tc_removed = modify_or_truncate_jsonl(transcript_compact_path, cutoff_step, modify_step=(result_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)

            cf_rem, cf_del = modify_or_truncate_chunks(chunks_full_dir, cutoff_step, modify_step=(result_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)
            cc_rem, cc_del = modify_or_truncate_chunks(chunks_compact_dir, cutoff_step, modify_step=(result_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)

            hist_removed = count_or_filter_history(history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=False, prompt_cutoff_ms=prompt_cutoff_ms)

            if os.path.exists(proto_cache_path):
                os.remove(proto_cache_path)
            if os.path.exists(presence_lock_path):
                try:
                    os.remove(presence_lock_path)
                except OSError:
                    pass

            messages_removed = purge_messages_after_cut(messages_dir, cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids)
            remove_future_subagents(base_dir, conv_id, cutoff_step)

            st_purged, _, _ = sync_or_prune_step_dirs(steps_dir, cutoff_step, modify_step=result_step, old_str=old_str, new_str=new_str,
                                                      dry_run=False, whole_result=(changes_text and not replace_old))
            tasks_purged = prune_tasks_dir(tasks_dir, cutoff_step + 1, dry_run=False)

            print(f"Successfully executed Intervene Mode on conversation {conv_id} at Step {target_step} ({tool_name}):")
            if count > 0 or new_str:
                print(f"  - Modified step_payload of Step {result_step} (Tool Result).")
            if task_status:
                print(f"  - Task status: {task_status}.")
            if task_exit_code is not None:
                print(f"  - Task exit code: {task_exit_code}.")
            if log_updated:
                print(f"  - Updated task log: tasks/{task_id}.log ({len(output_text)} bytes).")
            print(f"  - Deleted {steps_to_delete} downstream step(s) from 'steps' table.")
            print(f"  - Remaining steps count: {remaining_steps} (steps 0 to {result_step}).")
            print(f"  - Truncated {tf_removed} line(s) from transcript_full.jsonl and {tc_removed} line(s) from transcript.jsonl.")
            if cf_rem + cc_rem > 0 or cf_del + cc_del > 0:
                print(f"  - Cleaned chunk logs: truncated {cf_rem + cc_rem} record(s), purged {cf_del + cc_del} empty chunk file(s).")
            if hist_removed > 0:
                print(f"  - Filtered {hist_removed} discarded entry(ies) from history.jsonl.")
            if messages_removed > 0:
                print(f"  - Purged {messages_removed} post-rewind system message(s).")
            if tasks_purged > 0:
                print(f"  - Purged {tasks_purged} post-rewind background task log(s).")
            if st_purged > 0:
                print(f"  - Purged {st_purged} downstream step output artifact directory(ies).")
            print(f"  - Armed conversation_summaries.db (step_count={remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1).")
            print(f"  - Purged protobuf summary cache: jetbox_summaries_proto.pb.")
            if discrepancy_lines:
                print_standout_box(discrepancy_lines, border_char="!", file=sys.stderr)
            print(f"\nYou can now resume Antigravity with:")
            print(f"  {resume_command(base_dir, conv_id)}")
            return task_id

        else:
            # Category G: task_notification (SYSTEM_MESSAGE at target_step)
            row_target = cur.execute("SELECT idx, step_type, step_payload FROM steps WHERE idx = ?", (target_step,)).fetchone()
            if not row_target:
                raise ValueError(f"Target step {target_step} does not exist in DB.")
            _, s_step_type, orig_payload = row_target
            if s_step_type != 101:
                raise ValueError(f"Step {target_step} has step_type {s_step_type}, expected 101 (SYSTEM_MESSAGE / task notification).")

            proto_msg_id, proto_sender, proto_content = extract_subagent_msg_info(orig_payload)
            sender = detail or proto_sender

            step_iso_ts = None
            orig_transcript_content = None
            if os.path.exists(src_tf):
                with open(src_tf, "r", encoding="utf-8", errors="surrogateescape") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            d = json.loads(line)
                            if d.get("step_index") == target_step:
                                step_iso_ts = d.get("created_at")
                                orig_transcript_content = d.get("content", "")
                                if not sender:
                                    m = re.search(r"sender=([^\s\"\'<>]+?task-\d+)", orig_transcript_content)
                                    if m:
                                        sender = m.group(1)
                                    if not proto_content:
                                        m_content = re.search(r"content=(.*?)(\n</SYSTEM_MESSAGE>|$)", orig_transcript_content, re.DOTALL)
                                        if m_content:
                                            proto_content = m_content.group(1)
                                break
                        except Exception:
                            pass

            if not step_iso_ts:
                step_iso_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            src_messages_dir = messages_dir
            if not os.path.isdir(src_messages_dir) and source_base_dir:
                src_messages_dir = os.path.join(source_base_dir, "brain", src_cid, ".system_generated", "messages")

            matched_msg_file = None
            matched_msg_data = None
            msg_id = proto_msg_id
            priority = "MESSAGE_PRIORITY_HIGH"

            if os.path.isdir(src_messages_dir):
                if msg_id:
                    cand = os.path.join(src_messages_dir, f"{msg_id}.json")
                    if os.path.exists(cand):
                        try:
                            with open(cand, "r", encoding="utf-8") as f:
                                matched_msg_data = json.load(f)
                            matched_msg_file = cand
                            priority = matched_msg_data.get("priority", priority)
                            if not sender:
                                sender = matched_msg_data.get("sender")
                        except Exception:
                            pass

                # A notification that names its message has only that file. One that names none is looked for by its
                # task, and never as any task's message, which would rewrite another notification.
                if not matched_msg_file and not msg_id and sender:
                    for mf in sorted(files_in(src_messages_dir, "*.json")):
                        if os.path.basename(mf) == "read.json":
                            continue
                        try:
                            with open(mf, "r", encoding="utf-8") as f:
                                d = json.load(f)
                                snd = d.get("sender", "")
                                if snd == sender:
                                    matched_msg_file = mf
                                    matched_msg_data = d
                                    msg_id = d.get("id")
                                    sender = snd
                                    priority = d.get("priority", priority)
                                    break
                        except Exception:
                            pass

            if not msg_id:
                msg_id = str(uuid.uuid4())
            if not sender:
                sender = f"{conv_id}/task-{target_step}"

            task_id = None
            m_tid = re.search(r"task-(\d+)", sender)
            if m_tid:
                task_id = f"task-{m_tid.group(1)}"
            elif proto_content:
                m_tid = re.search(r"task-(\d+)", proto_content)
                if m_tid:
                    task_id = f"task-{m_tid.group(1)}"
            if task_id:
                output_text = per_task_output.get(task_id, default_output)

            if not changes_text:
                new_content = proto_content or ""
                old_str = new_str = ""
            elif replace_old and replace_new is not None:
                old_str = replace_old
                new_str = replace_new
                orig_text = proto_content or ""
                if old_str not in orig_text:
                    raise ValueError(f"Could not find '{clean_preview(old_str, 50)}' in step {target_step}, so the replacement was not applied. Nothing was changed.")
                new_content = orig_text.replace(old_str, new_str)
            elif replace_text is not None and not (task_status or task_exit_code is not None):
                new_content = replace_text
                old_str = proto_content or ""
                new_str = new_content
            elif file_content is not None and not (task_status or task_exit_code is not None):
                new_content = file_content
                old_str = proto_content or ""
                new_str = new_content
            else:
                ts_low = task_status.lower() if task_status else ("failed" if (task_exit_code is not None and task_exit_code != 0) else "finished")
                exit_code = task_exit_code if task_exit_code is not None else (0 if ts_low in ("finished", "completed") else 1)
                tid_label = sender or f"task-{target_step}"

                if ts_low in ("cancelled", "canceled"):
                    new_content = f'Task id "{tid_label}" has been cancelled by the user.'
                elif ts_low == "running":
                    new_content = f'Task id "{tid_label}" is currently running.'
                    if output_text is not None and output_text.strip():
                        new_content += f"\nOutput:\n{output_text}"
                elif ts_low in ("failed", "error") or exit_code != 0:
                    new_content = f'Task id "{tid_label}" finished with result:\n\nThe command exited with code {exit_code}.'
                    if output_text is not None and output_text.strip():
                        new_content += f"\nError:\n{output_text}"
                else:
                    new_content = f'Task id "{tid_label}" finished with result:\n\nThe command exited with code {exit_code}.'
                    if output_text is not None and output_text.strip():
                        new_content += f"\nOutput:\n{output_text}"

                old_str = proto_content or ""
                new_str = new_content

            if changes_text and orig_transcript_content:
                if not old_str or old_str not in orig_transcript_content:
                    old_str = orig_transcript_content
                    new_str = (
                        f"The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                        f"It is provided by the system as important information to pay attention to.\n\n"
                        f"<SYSTEM_MESSAGE>\n"
                        f"[Message] timestamp={step_iso_ts} sender={sender} priority={priority} content={new_content}\n"
                        f"</SYSTEM_MESSAGE>"
                    )

            # Only the text changes, so the step keeps its timestamps, IDs and the fields this tool does not know.
            # A message with no text in the database has nothing to edit, and has to be written from scratch.
            new_payload = orig_payload
            count = 0
            if changes_text and proto_content:
                escaped_pair = (json.dumps(proto_content, ensure_ascii=False)[1:-1].encode("utf-8"),
                                json.dumps(new_content, ensure_ascii=False)[1:-1].encode("utf-8"))
                new_payload, count = replace_in_result(orig_payload, proto_content.encode("utf-8"), new_content.encode("utf-8"),
                                                       alternatives=[escaped_pair])
            if changes_text and count == 0:
                new_payload = build_system_message_payload(
                    conv_id,
                    target_step,
                    msg_id,
                    new_content,
                    step_iso_ts,
                    sender=sender,
                    priority=priority
                )

            cutoff_step = target_step

            remaining_steps = cur.execute("SELECT COUNT(*) FROM steps WHERE idx <= ?", (cutoff_step,)).fetchone()[0]
            steps_to_delete = cur.execute("SELECT COUNT(*) FROM steps WHERE idx > ?", (cutoff_step,)).fetchone()[0]
            last_user_input = cur.execute(
                "SELECT MAX(idx) FROM steps WHERE step_type = ? AND idx <= ?",
                (STEP_TYPE_USER_INPUT, cutoff_step)
            ).fetchone()[0]
            if last_user_input is None:
                last_user_input = -1

            cutoff_ms, prompt_cutoff_ms, rewound_prompts = discarded_timeline(src_tf, cutoff_step + 1)
            discrepancy_lines = check_task_log_discrepancy(
                target_step=target_step,
                task_id=task_id,
                output_text=output_text,
                keep_task_log=keep_task_log,
                base_dir=base_dir,
                conv_id=src_cid,
                source_base_dir=source_base_dir,
                replace_old=replace_old,
                replace_new=replace_new,
                replace_text=replace_text,
                replace_file=replace_file,
                task_status=task_status,
                task_exit_code=task_exit_code
            )

            kept_ids = kept_message_ids(cur, cutoff_step)
            redeliver_ids = discarded_message_ids(cur, cutoff_step)
            if dry_run:
                purge_messages_after_cut(os.path.join(source_base_dir or base_dir, "brain", src_cid, ".system_generated", "messages"), cutoff_ms, keep_ids=kept_ids, redeliver_ids=redeliver_ids, dry_run=True)
                if source_conv_id:
                    print(f"[DRY-RUN] Target Conversation ID: {conv_id} (Forked from {source_conv_id})")
                else:
                    print(f"[DRY-RUN] Conversation ID: {conv_id}")
                print(f"[DRY-RUN] Intervene Mode: Background Task Notification Step {target_step} ({sender})")
                if task_status:
                    print(f"[DRY-RUN] Task status: {task_status}")
                if task_exit_code is not None:
                    print(f"[DRY-RUN] Task exit code: {task_exit_code}")
                if changes_text:
                    print(f"[DRY-RUN] Reconstructed task notification message: '{clean_preview(new_content, 70)}'")
                if task_id and output_text is not None:
                    print(f"[DRY-RUN] Would update task log: tasks/{task_id}.log ({len(output_text)} bytes)")
                print(f"[DRY-RUN] Would delete {steps_to_delete} downstream step(s) from 'steps' table.")
                remove_future_subagents(source_base_dir or base_dir, src_cid, cutoff_step, dry_run=True)
                if discrepancy_lines:
                    print_standout_box(discrepancy_lines, border_char="!", file=sys.stderr)
                return task_id

            if changes_text:
                cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (new_payload, target_step))
            cur.execute("DELETE FROM steps WHERE idx > ?", (cutoff_step,))
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            trim_turn_metadata(cur, tables)
            if "parent_references" in tables:
                cur.execute("DELETE FROM parent_references WHERE idx > ?", (cutoff_step,))
            if "battle_mode_infos" in tables:
                cur.execute("DELETE FROM battle_mode_infos WHERE idx > ?", (cutoff_step,))
            conn.commit()

            if os.path.exists(summary_db_path):
                with open_database(summary_db_path) as s_conn:
                    s_cur = s_conn.cursor()
                    s_cur.execute("""
                        UPDATE conversation_summaries
                        SET step_count = ?,
                            last_user_input_step_index = ?,
                            status = 'CASCADE_RUN_STATUS_RUNNING',
                            not_fully_idle = 1,
                            raw_summary = NULL
                        WHERE conversation_id = ?
                    """, (remaining_steps, last_user_input, conv_id))

            log_updated = False
            if output_text is not None and task_id:
                os.makedirs(tasks_dir, exist_ok=True)
                log_base = f"{task_id}.log" if not task_id.endswith(".log") else task_id
                log_path = os.path.join(tasks_dir, log_base)
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(output_text)
                log_updated = True

            msg_updated = False
            if not changes_text:
                pass
            elif matched_msg_file and os.path.exists(matched_msg_file):
                try:
                    with open(matched_msg_file, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    d["content"] = new_content
                    with open(matched_msg_file, "w", encoding="utf-8") as f:
                        json.dump(d, f, indent=2)
                    msg_updated = True
                except Exception:
                    pass
            elif os.path.isdir(messages_dir):
                msg_path = os.path.join(messages_dir, f"{msg_id}.json")
                try:
                    with open(msg_path, "w", encoding="utf-8") as f:
                        json.dump({
                            "id": msg_id,
                            "recipient": conv_id,
                            "sender": sender,
                            "priority": priority,
                            "timestamp": step_iso_ts,
                            "hideFromUser": True,
                            "content": new_content
                        }, f, indent=2)
                    msg_updated = True
                    matched_msg_file = msg_path
                except Exception:
                    pass

            tf_removed = modify_or_truncate_jsonl(transcript_full_path, cutoff_step, modify_step=(cutoff_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)
            tc_removed = modify_or_truncate_jsonl(transcript_compact_path, cutoff_step, modify_step=(cutoff_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)

            cf_rem, cf_del = modify_or_truncate_chunks(chunks_full_dir, cutoff_step, modify_step=(cutoff_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)
            cc_rem, cc_del = modify_or_truncate_chunks(chunks_compact_dir, cutoff_step, modify_step=(cutoff_step if changes_text else None), old_str=old_str, new_str=new_str, dry_run=False)

            hist_removed = count_or_filter_history(history_path, conv_id, cutoff_ms, rewound_prompts, dry_run=False, prompt_cutoff_ms=prompt_cutoff_ms)

            if os.path.exists(proto_cache_path):
                os.remove(proto_cache_path)
            if os.path.exists(presence_lock_path):
                try:
                    os.remove(presence_lock_path)
                except OSError:
                    pass

            messages_removed = purge_messages_after_cut(messages_dir, cutoff_ms, keep_file=matched_msg_file, keep_ids=kept_ids, redeliver_ids=redeliver_ids)
            remove_future_subagents(base_dir, conv_id, cutoff_step)

            # Passing modify_step keeps the selected step's own folder, which is otherwise treated as discarded
            st_purged, _, _ = sync_or_prune_step_dirs(steps_dir, cutoff_step, modify_step=cutoff_step, dry_run=False)
            tasks_purged = prune_tasks_dir(tasks_dir, cutoff_step + 1, dry_run=False)

            print(f"Successfully executed Intervene Mode on conversation {conv_id} at Step {target_step} (Task Notification: {sender}):")
            print(f"  - Reconstructed step_payload for Step {target_step} (SYSTEM_MESSAGE).")
            if task_status:
                print(f"  - Task status: {task_status}.")
            if task_exit_code is not None:
                print(f"  - Task exit code: {task_exit_code}.")
            if log_updated:
                print(f"  - Updated task log: tasks/{task_id}.log ({len(output_text)} bytes).")
            if msg_updated:
                print(f"  - Synchronized message artifact: messages/{msg_id}.json.")
            print(f"  - Deleted {steps_to_delete} downstream step(s) from 'steps' table.")
            print(f"  - Remaining steps count: {remaining_steps} (steps 0 to {target_step}).")
            print(f"  - Truncated {tf_removed} line(s) from transcript_full.jsonl and {tc_removed} line(s) from transcript.jsonl.")
            if cf_rem + cc_rem > 0 or cf_del + cc_del > 0:
                print(f"  - Cleaned chunk logs: truncated {cf_rem + cc_rem} record(s), purged {cf_del + cc_del} empty chunk file(s).")
            if hist_removed > 0:
                print(f"  - Filtered {hist_removed} discarded entry(ies) from history.jsonl.")
            if messages_removed > 0:
                print(f"  - Purged {messages_removed} post-rewind system message(s).")
            if tasks_purged > 0:
                print(f"  - Purged {tasks_purged} post-rewind background task log(s).")
            if st_purged > 0:
                print(f"  - Purged {st_purged} downstream step output artifact directory(ies).")
            print(f"  - Armed conversation_summaries.db (step_count={remaining_steps}, status='CASCADE_RUN_STATUS_RUNNING', not_fully_idle=1).")
            print(f"  - Purged protobuf summary cache: jetbox_summaries_proto.pb.")
            if discrepancy_lines:
                print_standout_box(discrepancy_lines, border_char="!", file=sys.stderr)
            print(f"\nYou can now resume Antigravity with:")
            print(f"  {resume_command(base_dir, conv_id)}")
            return task_id


def folder_prefix(conv_id: str) -> str:
    """How a path names one of the conversation's step folders, up to the step's number."""
    return f"{conv_id}/.system_generated/steps/"


def renumber_folder_text(text: str, conv_id: str, removed_step: int) -> str:
    """Points every reference in a text to a later step's folder at the folder's number once the folders moved down."""
    pattern = re.escape(folder_prefix(conv_id)) + r"(\d+)/"

    def move(match):
        number = int(match.group(1))
        return f"{folder_prefix(conv_id)}{number - 1 if number > removed_step else number}/"

    return re.sub(pattern, move, text)


def renumber_folder_references(data: bytes, conv_id: str, removed_step: int) -> bytes:
    """
    The same for a stored step, recalculating the lengths around each path, as a number can lose a digit. Numbers
    are moved from the lowest up, so a reference that was moved is never moved again.
    """
    prefix = folder_prefix(conv_id).encode("utf-8")
    numbers = sorted({int(number) for number in re.findall(re.escape(prefix) + rb"(\d+)/", data)})
    for number in numbers:
        if number > removed_step:
            data, _ = replace_in_bytes(data, prefix + f"{number}/".encode("utf-8"), prefix + f"{number - 1}/".encode("utf-8"))
    return data


def renumber_record(value, conv_id: str, removed_step: int):
    """renumber_folder_text for every text of a transcript record."""
    if isinstance(value, str):
        return renumber_folder_text(value, conv_id, removed_step)
    if isinstance(value, list):
        return [renumber_record(item, conv_id, removed_step) for item in value]
    if isinstance(value, dict):
        return {key: renumber_record(item, conv_id, removed_step) for key, item in value.items()}
    return value


def remove_step_and_shift_lines(lines, remove_step: int, conv_id: str | None = None) -> tuple[list[str], int]:
    """
    Removes the line for remove_step and shifts step_index by -1 for steps > remove_step. With conv_id, paths to
    the conversation's step folders follow the folders, which move the same way.
    """
    kept = []
    removed = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            idx = data.get("step_index")
            if idx is not None and idx == remove_step:
                removed += 1
                continue
            changed = renumber_record(data, conv_id, remove_step) if conv_id else data
            if idx is not None and idx > remove_step:
                changed["step_index"] = idx - 1
            if changed != data or (idx is not None and idx > remove_step):
                line = json.dumps(changed, ensure_ascii=False) + "\n"
            kept.append(line if line.endswith("\n") else line + "\n")
        except Exception:
            kept.append(line if line.endswith("\n") else line + "\n")
    return kept, removed


def remove_step_and_shift_jsonl(path: str, remove_step: int, dry_run: bool = False, conv_id: str | None = None) -> int:
    """Applies remove_step_and_shift_lines to a transcript file. Returns number of removed lines."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
        kept, removed = remove_step_and_shift_lines(f, remove_step, conv_id)
    # Written even if the line was not there: a transcript can leave a step out, and later steps still move
    if not dry_run:
        with open(path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept)
    return removed


def remove_step_and_shift_chunks(chunks_dir: str, remove_step: int, dry_run: bool = False,
                                 conv_id: str | None = None) -> tuple[int, int]:
    """Applies step removal and index shift across chunk files."""
    return rewrite_chunks(chunks_dir, lambda lines: remove_step_and_shift_lines(lines, remove_step, conv_id), dry_run)


def remove_step_dir_and_shift(steps_dir: str, remove_step: int) -> None:
    """Removes a step's folder and renumbers the later ones, so that each output stays with its step."""
    if not os.path.isdir(steps_dir):
        return
    numbers = sorted(int(entry) for entry in os.listdir(steps_dir)
                     if entry.isdigit() and os.path.isdir(os.path.join(steps_dir, entry)))
    for number in numbers:
        if number == remove_step:
            shutil.rmtree(os.path.join(steps_dir, str(number)))
        elif number > remove_step:
            os.rename(os.path.join(steps_dir, str(number)), os.path.join(steps_dir, str(number - 1)))


# Where a real step stores its own index: in step_payload, its metadata and a wrapped copy of it, and in the metadata column
PAYLOAD_INDEX_FIELDS = frozenset({(5, 20, 2), (140, 2, 6, 2, 5, 20, 2)})
METADATA_INDEX_FIELDS = frozenset({(20, 2)})


def set_stored_step_index(data: bytes, old_index: int, new_index: int, index_fields: frozenset,
                          path: tuple[int, ...] = ()) -> bytes:
    """Changes the index a step stores about itself. Data that is not a real step's layout is returned as it is."""
    try:
        fields = parse_fields(data)
    except ValueError:
        return data
    new_fields = []
    for fn, wt, val in fields:
        here = path + (fn,)
        if wt == 0 and here in index_fields and val == old_index:
            val = new_index
        elif wt == 2 and any(field[:len(here)] == here for field in index_fields):
            val = set_stored_step_index(val, old_index, new_index, index_fields, here)
        new_fields.append((fn, wt, val))
    return serialize_fields(new_fields)


def shift_stored_step_numbers(cur: sqlite3.Cursor, conv_id: str, removed_step: int) -> None:
    """
    Updates what later steps store about their own position, after the rows moved down by one. Any step can name
    another step's folder, such as a view of a saved page, so every step's paths to moved folders are updated too.
    """
    columns = {row[1] for row in cur.execute("PRAGMA table_info(steps)").fetchall()}
    has_metadata = "metadata" in columns
    selected = "idx, step_payload, metadata" if has_metadata else "idx, step_payload, NULL"
    for new_index, payload, metadata in cur.execute(f"SELECT {selected} FROM steps").fetchall():
        moved = new_index >= removed_step
        if payload:
            new_payload = set_stored_step_index(payload, new_index + 1, new_index, PAYLOAD_INDEX_FIELDS) if moved else payload
            new_payload = renumber_folder_references(new_payload, conv_id, removed_step)
            if new_payload != payload:
                cur.execute("UPDATE steps SET step_payload = ? WHERE idx = ?", (new_payload, new_index))
        if metadata and moved:
            metadata = set_stored_step_index(metadata, new_index + 1, new_index, METADATA_INDEX_FIELDS)
            cur.execute("UPDATE steps SET metadata = ? WHERE idx = ?", (metadata, new_index))


# How a typed prompt is stored and sent: wrapped in tags, with the local time added. The same rule as interceptor.py:
# a prompt is a kickstart only if what was typed is the token and nothing else, so a real prompt quoting it stays.
USER_REQUEST = re.compile(r"\s*<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>\s*(?:<ADDITIONAL_METADATA>.*</ADDITIONAL_METADATA>\s*)?", re.DOTALL)


def typed_prompt(text: str) -> str:
    """Returns what the user typed, without the request wrapper if there is one."""
    match = USER_REQUEST.fullmatch(text)
    return match.group(1) if match else text.strip()


def stored_texts(data: bytes) -> list[str]:
    """Every value a stored prompt holds, at any depth, read as text."""
    texts = [data.decode("utf-8", errors="replace")]
    try:
        fields = parse_fields(data)
    except ValueError:
        return texts
    for _, wt, val in fields:
        if wt == 2 and val:
            texts.extend(stored_texts(val))
    return texts


DEFAULT_KICKSTART_TOKEN = "__AGY_KICKSTART__"


def kickstart_tokens() -> list[str]:
    """
    The tokens the proxy strips, read the way interceptor.py reads them: the token saved in ~/.kickstart_token, then
    AGY_KICKSTART_TOKEN, or the default when that is not set. An empty value is no token.
    """
    tokens = []
    token_file = os.path.expanduser("~/.kickstart_token")
    if os.path.isfile(token_file):
        try:
            with open(token_file, "r", encoding="utf-8") as f:
                file_token = f.read().strip()
        except (OSError, UnicodeDecodeError):
            # The proxy ignores a file it cannot read, so it strips nothing for it
            file_token = ""
        if file_token:
            tokens.append(file_token)
    environment_token = os.environ.get("AGY_KICKSTART_TOKEN", DEFAULT_KICKSTART_TOKEN)
    if environment_token and environment_token not in tokens:
        tokens.append(environment_token)
    return tokens


def kickstart_token_of(shown: str | None, payload: bytes | None, tokens: list[str]) -> str | None:
    """
    Returns the token a prompt consists of, or None if it is not a kickstart. Decides from the transcript line if
    there is one, or else from the prompt stored in the database.
    """
    for text in ([shown] if shown is not None else stored_texts(payload or b"")):
        typed = typed_prompt(text)
        if typed in tokens:
            return typed
    return None


def find_kickstart_notices(cur: sqlite3.Cursor, transcript_path: str, kickstart_steps: list[int]) -> tuple[list[int], list[str]]:
    """
    Returns the system notices straight after each kickstart prompt, and their message IDs. A prompted turn on a
    resumed session adds one, telling the model that its subagents and background tasks were stopped. It belongs to
    the kickstart, and the next request would still send it. Messages from tasks or subagents are real, and stay.
    """
    shown = {}
    if os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                shown[record.get("step_index")] = str(record.get("content", ""))
    notices, message_ids = [], []
    for k_step in kickstart_steps:
        step = k_step + 1
        while step not in kickstart_steps:
            row = cur.execute("SELECT step_type, step_payload FROM steps WHERE idx = ?", (step,)).fetchone()
            if not row or row[0] != 101:
                break
            msg_id, sender, _ = extract_subagent_msg_info(row[1] or b"")
            if sender is None:
                match = re.search(r"\bsender=(\S+)", shown.get(step, ""))
                sender = match.group(1) if match else None
            if sender != "system":
                break
            notices.append(step)
            if msg_id:
                message_ids.append(msg_id)
            step += 1
    return notices, message_ids


def execute_kickstart_cleanup(
    base_dir: str,
    conv_id: str,
    token: str | None = None,
    dry_run: bool = False,
    source_base_dir: str | None = None
) -> None:
    """
    Finds temporary kickstart step(s) made of 'token', or of any token the proxy strips if none is named,
    deletes them from SQLite steps table, decrements subsequent step indices, updates conversation_summaries.db
    and transcripts.
    """
    if not dry_run:
        refuse_if_open(base_dir, conv_id)
    tokens = [token] if token is not None else kickstart_tokens()
    inspect_dir = source_base_dir if (dry_run and source_base_dir) else base_dir
    conv_db_path = os.path.join(inspect_dir, "conversations", f"{conv_id}.db")
    if not os.path.exists(conv_db_path):
        raise FileNotFoundError(f"Conversation DB not found: {conv_db_path}")

    transcript_full_path = os.path.join(inspect_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    transcript_compact_path = os.path.join(inspect_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    chunks_full_dir = os.path.join(inspect_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    chunks_compact_dir = os.path.join(inspect_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    summary_db_path = os.path.join(inspect_dir, "conversation_summaries.db")
    history_path = os.path.join(inspect_dir, "history.jsonl")
    proto_cache_path = os.path.join(inspect_dir, "jetbox_summaries_proto.pb")
    presence_lock_path = os.path.join(inspect_dir, "presence", f"{conv_id}.lock")

    target_conv_db_path = os.path.join(base_dir, "conversations", f"{conv_id}.db")
    target_tf_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
    target_tc_path = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript.jsonl")
    target_chunks_full = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript_full")
    target_chunks_comp = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "chunks", "transcript")
    target_summary_db = os.path.join(base_dir, "conversation_summaries.db")
    target_history_path = os.path.join(base_dir, "history.jsonl")
    target_proto_cache = os.path.join(base_dir, "jetbox_summaries_proto.pb")
    target_presence_lock = os.path.join(base_dir, "presence", f"{conv_id}.lock")

    # Finding the kickstarts reads the source for a dry run of a copy, and the folder it changes otherwise
    with open_database(conv_db_path) as conn:
        cur = conn.cursor()

        # Find candidate kickstart steps in DB
        candidate_rows = cur.execute(
            "SELECT idx, step_payload FROM steps WHERE step_type = ?",
            (STEP_TYPE_USER_INPUT,)
        ).fetchall()

        shown = {}
        if os.path.exists(transcript_full_path):
            with open(transcript_full_path, "r", encoding="utf-8", errors="surrogateescape") as f:
                for line in f:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict) and isinstance(record.get("content"), str):
                        shown[record.get("step_index")] = record["content"]

        matched_tokens = {idx: kickstart_token_of(shown.get(idx), payload, tokens) for idx, payload in candidate_rows}
        kickstart_steps = [idx for idx, _ in candidate_rows if matched_tokens[idx] is not None]

        if not kickstart_steps:
            named = " or ".join(f"'{candidate}'" for candidate in tokens) or "(none: AGY_KICKSTART_TOKEN is empty)"
            print(f"No kickstart step containing token {named} was found in conversation {conv_id}.")
            return

        notice_steps, notice_ids = find_kickstart_notices(cur, transcript_full_path, kickstart_steps)
        removed_steps = sorted(set(kickstart_steps) | set(notice_steps), reverse=True)

        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]

        if dry_run:
            print(f"[DRY-RUN] Conversation ID: {conv_id}")
            for n_step in notice_steps:
                print(f"[DRY-RUN] Would also delete Step {n_step}, the system notice added with the kickstart.")
            for k_step in sorted(kickstart_steps, reverse=True):
                print(f"[DRY-RUN] Found kickstart prompt at Step {k_step} containing token '{matched_tokens[k_step]}'.")
                print(f"[DRY-RUN] Would delete Step {k_step} from 'steps' table.")
                print(f"[DRY-RUN] Would shift all subsequent steps (> {k_step}) by -1.")
                if "parent_references" in tables:
                    p_count = cur.execute("SELECT COUNT(*) FROM parent_references WHERE idx = ?", (k_step,)).fetchone()[0]
                    if p_count:
                        print(f"[DRY-RUN] Would delete {p_count} entry(ies) from 'parent_references'.")
                if "battle_mode_infos" in tables:
                    b_count = cur.execute("SELECT COUNT(*) FROM battle_mode_infos WHERE idx = ?", (k_step,)).fetchone()[0]
                    if b_count:
                        print(f"[DRY-RUN] Would delete {b_count} entry(ies) from 'battle_mode_infos'.")
                tf_lines = remove_step_and_shift_jsonl(transcript_full_path, k_step, dry_run=True)
                tc_lines = remove_step_and_shift_jsonl(transcript_compact_path, k_step, dry_run=True)
                print(f"[DRY-RUN] Lines to remove and shift in transcript_full.jsonl: {tf_lines}")
                print(f"[DRY-RUN] Lines to remove and shift in transcript.jsonl: {tc_lines}")
            return

    # Live execution: operate on target DB
    with open_database(target_conv_db_path) as conn:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]

        for k_step in removed_steps:
            # 1. Update SQLite
            cur.execute("DELETE FROM steps WHERE idx = ?", (k_step,))
            cur.execute("UPDATE steps SET idx = idx - 1 WHERE idx > ?", (k_step,))
            shift_stored_step_numbers(cur, conv_id, k_step)
            if "parent_references" in tables:
                cur.execute("DELETE FROM parent_references WHERE idx = ?", (k_step,))
                cur.execute("UPDATE parent_references SET idx = idx - 1 WHERE idx > ?", (k_step,))
            if "battle_mode_infos" in tables:
                cur.execute("DELETE FROM battle_mode_infos WHERE idx = ?", (k_step,))
                cur.execute("UPDATE battle_mode_infos SET idx = idx - 1 WHERE idx > ?", (k_step,))

            # 2. Update transcripts
            remove_step_and_shift_jsonl(target_tf_path, k_step, dry_run=False, conv_id=conv_id)
            remove_step_and_shift_jsonl(target_tc_path, k_step, dry_run=False, conv_id=conv_id)

            # 3. Update chunk logs
            remove_step_and_shift_chunks(target_chunks_full, k_step, dry_run=False, conv_id=conv_id)
            remove_step_and_shift_chunks(target_chunks_comp, k_step, dry_run=False, conv_id=conv_id)

            # 4. Update step folders
            remove_step_dir_and_shift(os.path.join(base_dir, "brain", conv_id, ".system_generated", "steps"), k_step)

        conn.commit()

        # Calculate remaining step counts and last user input
        remaining_steps = cur.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        last_user_input = cur.execute("SELECT MAX(idx) FROM steps WHERE step_type = ?", (STEP_TYPE_USER_INPUT,)).fetchone()[0]
        if last_user_input is None:
            last_user_input = -1

    # 5. Update conversation_summaries.db
    if os.path.exists(target_summary_db):
        with open_database(target_summary_db) as s_conn:
            s_cur = s_conn.cursor()
            s_cur.execute("""
                UPDATE conversation_summaries
                SET step_count = ?,
                    last_user_input_step_index = ?,
                    status = 'CASCADE_RUN_STATUS_IDLE',
                    not_fully_idle = 0,
                    raw_summary = NULL
                WHERE conversation_id = ?
            """, (remaining_steps, last_user_input, conv_id))
            s_conn.commit()

    # 6. Filter history.jsonl
    if os.path.exists(target_history_path):
        kept_hist = []
        with open(target_history_path, "r", encoding="utf-8", errors="surrogateescape") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except ValueError:
                    entry = None
                # Only this session's kickstart: a real prompt quoting the token, and other sessions, stay
                if (isinstance(entry, dict) and entry.get("conversationId") == conv_id
                        and isinstance(entry.get("display"), str) and typed_prompt(entry["display"]) in tokens):
                    continue
                kept_hist.append(line)
        with open(target_history_path, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.writelines(kept_hist)

    # 7. Remove the notices' message files, and their entries in read.json
    target_messages = os.path.join(base_dir, "brain", conv_id, ".system_generated", "messages")
    for msg_id in notice_ids:
        for leftover in (os.path.join(target_messages, f"{msg_id}.json"), undelivered_marker(target_messages, msg_id)):
            if os.path.isfile(leftover):
                os.remove(leftover)
    if notice_ids and os.path.isdir(target_messages):
        prune_orphan_read_json(target_messages)

    # 8. Purge caches
    if os.path.exists(target_proto_cache):
        os.remove(target_proto_cache)
    if os.path.exists(target_presence_lock):
        try:
            os.remove(target_presence_lock)
        except OSError:
            pass

    print(f"Successfully cleaned kickstart step(s) {kickstart_steps} from conversation {conv_id}:")
    print(f"  - Deleted dummy kickstart user step(s) and decremented subsequent step indices.")
    if notice_steps:
        print(f"  - Deleted {len(notice_steps)} system notice(s) added with the kickstart: step(s) {sorted(notice_steps)}.")
    print(f"  - Updated 'steps' table (total steps now: {remaining_steps}).")
    print(f"  - Synchronized transcript_full.jsonl, transcript.jsonl, and chunk logs.")
    print(f"  - Updated conversation_summaries.db (step_count={remaining_steps}, last_user_input={last_user_input}, status='CASCADE_RUN_STATUS_IDLE').")
    print(f"  - Purged summary protobuf cache and presence locks.")


def copy_database(source: str, destination: str) -> None:
    """Copies through SQLite, because Antigravity's WAL databases can keep recent steps in a file beside the database."""
    # With no log beside it, "immutable" stops SQLite leaving new side files next to the original
    access = "mode=ro" if os.path.exists(f"{source}-wal") else "immutable=1"
    source_conn = sqlite3.connect(f"{pathlib.Path(os.path.abspath(source)).as_uri()}?{access}", uri=True)
    destination_conn = sqlite3.connect(destination)
    try:
        source_conn.backup(destination_conn)
    finally:
        destination_conn.close()
        source_conn.close()


def setup_fork_destination(
    base_dir: str,
    parent_conv_id: str,
    fork_conv_id: str,
    branch_name: str,
    target_step: int,
    dry_run: bool = False,
    intervention_type: str = "",
    details: str = ""
) -> None:
    """Prepares the forked conversation SQLite database and brain directory, and records branch lineage."""
    conv_dir = os.path.join(base_dir, "conversations")
    parent_db = os.path.join(conv_dir, f"{parent_conv_id}.db")
    fork_db = os.path.join(conv_dir, f"{fork_conv_id}.db")
    parent_brain = os.path.join(base_dir, "brain", parent_conv_id)
    fork_brain = os.path.join(base_dir, "brain", fork_conv_id)
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")

    if not os.path.exists(parent_db):
        raise FileNotFoundError(f"Source conversation database not found at {parent_db}")

    if dry_run:
        print(f"[DRY-RUN] Fork source: {parent_conv_id}")
        print(f"[DRY-RUN] Fork destination: {fork_conv_id} (branch: '{branch_name}')")
        print(f"[DRY-RUN] Would copy DB: {parent_db} -> {fork_db}")
        if os.path.exists(parent_brain):
            print(f"[DRY-RUN] Would copy brain directory: {parent_brain} -> {fork_brain}")
        print(f"[DRY-RUN] Would register in conversation_summaries.db and conversation_lineage table")
        return

    # 1. Copy conversation database
    os.makedirs(conv_dir, exist_ok=True)
    copy_database(parent_db, fork_db)

    # 2. Copy brain directory if present
    if os.path.exists(parent_brain):
        os.makedirs(os.path.dirname(fork_brain), exist_ok=True)
        shutil.copytree(parent_brain, fork_brain, symlinks=False, dirs_exist_ok=True)

    # 3. Register fork in conversation_summaries.db and conversation_lineage
    now_iso = datetime.now(timezone.utc).isoformat()
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as s_conn:
            s_conn.row_factory = sqlite3.Row
            s_cur = s_conn.cursor()

            # Ensure lineage table exists
            s_cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_lineage (
                    fork_id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL,
                    fork_step INTEGER NOT NULL,
                    branch_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    intervention_type TEXT DEFAULT '',
                    details TEXT DEFAULT ''
                )
            """)

            # Check existing columns in conversation_summaries
            table_cols = [r[1] for r in s_cur.execute("PRAGMA table_info(conversation_summaries)").fetchall()]
            parent_row = s_cur.execute(
                "SELECT * FROM conversation_summaries WHERE conversation_id = ?",
                (parent_conv_id,)
            ).fetchone()

            if parent_row:
                row_dict = dict(parent_row)
                row_dict["conversation_id"] = fork_conv_id
                if "title" in table_cols:
                    orig_title = row_dict.get("title", "") or ""
                    row_dict["title"] = f"[{branch_name}] {orig_title}".strip()
                if "last_modified_time" in table_cols:
                    row_dict["last_modified_time"] = now_iso

                insert_cols = [c for c in table_cols if c in row_dict]
                col_names = ", ".join(insert_cols)
                placeholders = ", ".join(["?" for _ in insert_cols])
                values = [row_dict[c] for c in insert_cols]
                s_cur.execute(
                    f"INSERT OR REPLACE INTO conversation_summaries ({col_names}) VALUES ({placeholders})",
                    values
                )
            else:
                # Fallback insertion if parent summary row was missing
                s_cur.execute("""
                    INSERT OR REPLACE INTO conversation_summaries (
                        conversation_id, title, preview, step_count, last_modified_time,
                        workspace_uris, status, parent_conversation_id, last_user_input_time
                    ) VALUES (?, ?, '', 0, ?, '', '', '', ?)
                """, (fork_conv_id, f"[{branch_name}] Fork @ Step {target_step}", now_iso, now_iso))

            # Record lineage
            s_cur.execute("""
                INSERT OR REPLACE INTO conversation_lineage (
                    fork_id, parent_id, fork_step, branch_name, created_at, intervention_type, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (fork_conv_id, parent_conv_id, target_step, branch_name, now_iso, intervention_type, details))
            s_conn.commit()


TOOL_INTERVENTION_CATEGORIES = ("tool_call_read", "tool_call_command", "tool_call_write", "tool_call_web", "tool_call_inquiry")
TASK_INTERVENTION_CATEGORIES = ("tool_call_task", "task_notification")


def validate_fork_request(category: str, target_step: int, kwargs: dict, task_output: str | list[str] | None,
                          keep_task_log: bool) -> None:
    """Raises ValueError for a fork that could not produce a correct result, before anything is copied."""
    if category == "subagent_report" or category in TASK_INTERVENTION_CATEGORIES:
        shown_step = target_step + 1 if category == "tool_call_task" else target_step
        check_replacement_pair(shown_step, kwargs.get("replace_old"), kwargs.get("replace_new"))
    if category in ("prompt", "model_response", "subagent_report"):
        return
    if category not in TOOL_INTERVENTION_CATEGORIES + TASK_INTERVENTION_CATEGORIES:
        raise ValueError(f"Cannot fork at a step of type '{category}'.")

    has_content = any(kwargs.get(key) for key in (
        "replace_old", "replace_text", "replace_file", "replace_web_content", "choice", "write_in", "task_status"
    ))
    # These two are meaningful when empty or zero: a default simulated error and a clean exit
    has_content = has_content or kwargs.get("simulate_error") is not None or kwargs.get("task_exit_code") is not None
    if category in TASK_INTERVENTION_CATEGORIES:
        has_content = has_content or task_output is not None or keep_task_log
    if not has_content:
        raise ValueError(f"Forking at a step of type '{category}' requires intervention content.")


def replace_identifiers(value, replacements: dict[str, str]):
    """Swaps IDs inside a stored value. Protobuf records lengths, so a change of length must rewrite them."""
    if isinstance(value, str):
        for old, new in replacements.items():
            value = value.replace(old, new)
    elif isinstance(value, bytes):
        for old, new in replacements.items():
            old_bytes, new_bytes = old.encode("utf-8"), new.encode("utf-8")
            if old_bytes in value:
                same_length = len(old_bytes) == len(new_bytes)
                value = value.replace(old_bytes, new_bytes) if same_length else replace_in_bytes(value, old_bytes, new_bytes)[0]
    return value


def rewrite_conversation_ids(base_dir: str, conv_ids: list[str], replacements: dict[str, str]) -> None:
    """
    Makes copied conversations their own. Antigravity looks a conversation up by the ID stored inside its
    database, and every step and task name repeats it, so a plain copy would still act as the original.
    """
    for conv_id in conv_ids:
        with open_database(os.path.join(base_dir, "conversations", f"{conv_id}.db")) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if "trajectory_meta" in tables:
                for (trajectory_id,) in conn.execute("SELECT trajectory_id FROM trajectory_meta").fetchall():
                    if trajectory_id:
                        replacements.setdefault(trajectory_id, str(uuid.uuid4()))

    for conv_id in conv_ids:
        with open_database(os.path.join(base_dir, "conversations", f"{conv_id}.db")) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            for table in tables:
                columns = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]
                column_list = ", ".join(f'"{column}"' for column in columns)
                for row in conn.execute(f'SELECT rowid, {column_list} FROM "{table}"').fetchall():
                    for column, value in zip(columns, row[1:]):
                        new_value = replace_identifiers(value, replacements)
                        if new_value != value:
                            conn.execute(f'UPDATE "{table}" SET "{column}" = ? WHERE rowid = ?', (new_value, row[0]))

        for folder, _, names in os.walk(os.path.join(base_dir, "brain", conv_id)):
            for name in names:
                path = os.path.join(folder, name)
                if os.path.islink(path):
                    continue
                with open(path, "rb") as f:
                    data = f.read()
                new_data = replace_identifiers(data, replacements)
                if new_data != data:
                    # Later cleanup goes by modification time, so this rewrite must not look like a recent change
                    times = os.stat(path)
                    with open(path, "wb") as f:
                        f.write(new_data)
                    os.utime(path, (times.st_atime, times.st_mtime))
                new_name = replace_identifiers(name, replacements)
                if new_name != name:
                    os.rename(path, os.path.join(folder, new_name))


def find_last_kept_step(base_dir: str, conv_id: str, target_step: int, category: str) -> int:
    """Returns the last step a fork keeps, which depends on what kind of step it was made at."""
    if category in ("prompt", "model_response"):
        return target_step - 1
    if category.startswith("tool_call_"):
        transcript = os.path.join(base_dir, "brain", conv_id, ".system_generated", "logs", "transcript_full.jsonl")
        with open_database(os.path.join(base_dir, "conversations", f"{conv_id}.db")) as conn:
            return find_last_result_step(conn.cursor(), transcript, target_step)
    return target_step


def clone_kept_subagents(base_dir: str, source_id: str, new_parent_id: str, last_kept_step: int | None,
                         replacements: dict[str, str], created: list[str], required_id: str | None = None) -> None:
    """
    Gives a fork its own copy of every subagent its steps still refer to. A resumed conversation and any
    intervention write to a subagent by its ID, so sharing one would change the original session's subagent.
    last_kept_step is None for a copied subagent, whose whole history is kept along with its own subagents.
    required_id is a subagent the fork is about to change, which must be copied whatever the steps say.
    """
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    children = []
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as conn:
            conn.row_factory = sqlite3.Row
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if "conversation_summaries" in tables:
                columns = [r[1] for r in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()]
                if "parent_conversation_id" in columns:
                    children = [dict(row) for row in conn.execute(
                        "SELECT * FROM conversation_summaries WHERE parent_conversation_id = ?", (source_id,)).fetchall()]
                if required_id and required_id not in {child["conversation_id"] for child in children}:
                    # The catalog may not link the subagent to its parent, but it must still be copied
                    row = conn.execute("SELECT * FROM conversation_summaries WHERE conversation_id = ?", (required_id,)).fetchone()
                    children.append(dict(row) if row else {"conversation_id": required_id, "_no_catalog_row": True})
    elif required_id:
        children.append({"conversation_id": required_id, "_no_catalog_row": True})
    if not children:
        return

    kept_payloads = []
    if last_kept_step is not None:
        with open_database(os.path.join(base_dir, "conversations", f"{new_parent_id}.db")) as conn:
            kept_payloads = [row[0] or b"" for row in conn.execute(
                "SELECT step_payload FROM steps WHERE idx <= ?", (last_kept_step,)).fetchall()]

    for child in children:
        child_id = child["conversation_id"]
        child_db = os.path.join(base_dir, "conversations", f"{child_id}.db")
        kept = (last_kept_step is None or child_id == required_id
                or any(child_id.encode("utf-8") in payload for payload in kept_payloads))
        if child_id == required_id and not os.path.exists(child_db):
            # With no copy, the intervention that follows would change the original subagent
            raise ValueError(
                f"Cannot fork at this report: the database of subagent {child_id} is missing, so the fork could not have its own copy."
            )
        if not kept or not os.path.exists(child_db):
            descriptor = os.path.join(base_dir, "brain", new_parent_id, ".system_generated", "subagents", f"{child_id}.json")
            if os.path.exists(descriptor):
                os.remove(descriptor)
            continue

        clone_id = str(uuid.uuid4())
        created.append(clone_id)
        replacements[child_id] = clone_id
        copy_database(child_db, os.path.join(base_dir, "conversations", f"{clone_id}.db"))
        child_brain = os.path.join(base_dir, "brain", child_id)
        if os.path.isdir(child_brain):
            # Links become copies, as in the parent's copy: a link kept as a link could lead back into the original
            shutil.copytree(child_brain, os.path.join(base_dir, "brain", clone_id), symlinks=False)

        if not child.get("_no_catalog_row"):
            row = dict(child, conversation_id=clone_id)
            if "parent_conversation_id" in row:
                row["parent_conversation_id"] = new_parent_id
            with open_database(summary_db_path) as conn:
                names = list(row)
                conn.execute(
                    f"INSERT OR REPLACE INTO conversation_summaries ({', '.join(names)}) VALUES ({', '.join('?' for _ in names)})",
                    [row[name] for name in names])

        clone_kept_subagents(base_dir, child_id, clone_id, None, replacements, created)


def remove_failed_fork(base_dir: str, fork_conv_id: str) -> None:
    """Removes everything a failed fork created, so it does not linger as an orphan conversation."""
    db_path = os.path.join(base_dir, "conversations", f"{fork_conv_id}.db")
    for path in (db_path, f"{db_path}-wal", f"{db_path}-shm", f"{db_path}-journal"):
        if os.path.exists(path):
            os.remove(path)
    shutil.rmtree(os.path.join(base_dir, "brain", fork_conv_id), ignore_errors=True)

    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    if os.path.exists(summary_db_path):
        with open_database(summary_db_path) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if "conversation_summaries" in tables:
                conn.execute("DELETE FROM conversation_summaries WHERE conversation_id = ?", (fork_conv_id,))
            if "conversation_lineage" in tables:
                conn.execute("DELETE FROM conversation_lineage WHERE fork_id = ?", (fork_conv_id,))


def execute_fork(
    base_dir: str,
    parent_conv_id: str,
    target_step: int,
    branch_name: str = "branch",
    dry_run: bool = False,
    arm_running: bool = False,
    category: str = "prompt",
    intervention_kwargs: dict = None,
    fork_conv_id: str = None,
    task_output: str | list[str] | None = None,
    keep_task_log: bool = False
) -> str:
    """
    Creates a non-destructive conversation fork/branch at target_step.
    Parent conversation state remains completely untouched.
    Returns the newly created fork conversation ID.
    """
    kwargs = dict(intervention_kwargs or {})
    validate_fork_request(category, target_step, kwargs, task_output, keep_task_log)

    fork_cid = fork_conv_id or str(uuid.uuid4())
    # A failed fork deletes its destination, so that destination must never be an existing conversation
    if (os.path.exists(os.path.join(base_dir, "conversations", f"{fork_cid}.db"))
            or os.path.exists(os.path.join(base_dir, "brain", fork_cid))):
        raise ValueError(f"Fork destination already exists: {fork_cid}")

    # Read from the parent now, because the fork's own transcript is truncated below
    future_tasks = find_future_task_logs(base_dir, parent_conv_id, target_step, category, kwargs.get("simulate_error"))
    unresolved_tasks = find_unresolved_task_logs(future_tasks, task_output, keep_task_log)
    if unresolved_tasks:
        names = ", ".join(task[0] for task in unresolved_tasks)
        raise ValueError(f"Task logs hold output from steps this fork discards: {names}. Decide what they should contain.")

    # Detect intervention type label for lineage record
    it_type = ""
    if category in TASK_INTERVENTION_CATEGORIES:
        if kwargs.get("task_status"):
            it_type = f"task_status={kwargs['task_status']}"
        elif kwargs.get("replace_old") or kwargs.get("replace_text") or kwargs.get("replace_file"):
            it_type = "tool_content_replacement"
        else:
            it_type = "task_log_override"
    elif category.startswith("tool_call_"):
        if kwargs.get("simulate_error") is not None:
            it_type = f"simulate_error={kwargs.get('simulate_error')}"
        elif kwargs.get("replace_old") or kwargs.get("replace_text") or kwargs.get("replace_file"):
            it_type = "tool_content_replacement"
        elif kwargs.get("choice") or kwargs.get("write_in"):
            it_type = "inquiry_selection"
        elif kwargs.get("replace_web_content"):
            it_type = "web_content_replacement"
    elif category == "subagent_report":
        it_type = f"subagent_exit={kwargs.get('subagent_exit', 'crash')}"
    elif arm_running or category == "model_response":
        it_type = "before_response_regeneration"

    src_bdir = base_dir if dry_run else None
    target_task = None
    created = [fork_cid]

    try:
        setup_fork_destination(
            base_dir=base_dir,
            parent_conv_id=parent_conv_id,
            fork_conv_id=fork_cid,
            branch_name=branch_name,
            target_step=target_step,
            dry_run=dry_run,
            intervention_type=it_type
        )

        if not dry_run:
            replacements = {parent_conv_id: fork_cid}
            last_kept_step = find_last_kept_step(base_dir, fork_cid, target_step, category)
            changed_subagent = None
            if category == "subagent_report":
                # Found from the parent, because the intervention below must never reach this original
                changed_subagent = kwargs.get("sender_uuid") or detect_step_info(base_dir, parent_conv_id, target_step)[1]
                kwargs["sender_uuid"] = changed_subagent
            clone_kept_subagents(base_dir, parent_conv_id, fork_cid, last_kept_step, replacements, created, changed_subagent)
            rewrite_conversation_ids(base_dir, created, replacements)
            # The request named the originals, so it must now name the copies
            for key in ("sender_uuid", "detail", "replace_old"):
                if kwargs.get(key):
                    kwargs[key] = replace_identifiers(kwargs[key], replacements)
            if len(created) > 1:
                print(f"  - Copied {len(created) - 1} subagent conversation(s) for this fork, so the originals stay untouched.")

        if category in ("prompt", "model_response"):
            execute_rewind(
                base_dir,
                fork_cid,
                target_step,
                dry_run=dry_run,
                source_base_dir=src_bdir,
                arm_running=arm_running,
                source_conv_id=(parent_conv_id if dry_run else None)
            )
        elif category in TOOL_INTERVENTION_CATEGORIES:
            execute_tool_intervene(
                base_dir,
                fork_cid,
                target_step,
                dry_run=dry_run,
                source_base_dir=src_bdir,
                source_conv_id=(parent_conv_id if dry_run else None),
                **kwargs
            )
        elif category == "subagent_report":
            execute_subagent_intervene(
                base_dir,
                fork_cid,
                target_step,
                dry_run=dry_run,
                source_base_dir=src_bdir,
                source_conv_id=(parent_conv_id if dry_run else None),
                **kwargs
            )
        elif category in TASK_INTERVENTION_CATEGORIES:
            target_task = execute_task_intervene(
                base_dir,
                fork_cid,
                target_step,
                category=category,
                task_output=task_output,
                keep_task_log=keep_task_log,
                dry_run=dry_run,
                source_base_dir=src_bdir,
                source_conv_id=(parent_conv_id if dry_run else None),
                **kwargs
            )

        write_future_task_logs(base_dir, fork_cid, future_tasks, task_output, skip_task=target_task, dry_run=dry_run)
    except BaseException:
        if not dry_run:
            for conv_id in created:
                remove_failed_fork(base_dir, conv_id)
        raise

    return fork_cid


def render_lineage_tree(base_dir: str) -> None:
    """Renders an ASCII tree representing the conversation multiverse DAG."""
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    if not os.path.exists(summary_db_path):
        print("No conversation_summaries.db found. No conversations to display.")
        return

    with open_database(summary_db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "conversation_summaries" not in tables:
            print("No conversation_summaries table found.")
            return

        summaries = {
            r["conversation_id"]: dict(r)
            for r in cur.execute("SELECT * FROM conversation_summaries").fetchall()
        }

        lineage_map = {}
        if "conversation_lineage" in tables:
            for r in cur.execute("SELECT * FROM conversation_lineage").fetchall():
                lineage_map[r["fork_id"]] = dict(r)

    children = {}
    roots = []
    all_conv_ids = set(summaries.keys())

    for cid, row in summaries.items():
        parent_id = row.get("parent_conversation_id") or ""
        if not parent_id and cid in lineage_map:
            parent_id = lineage_map[cid].get("parent_id", "")

        if parent_id and parent_id in all_conv_ids:
            children.setdefault(parent_id, []).append(cid)
        else:
            roots.append(cid)

    # A session can have no recorded time, which sorts first instead of failing to compare with a time
    roots.sort(key=lambda c: summaries[c].get("last_modified_time") or "")

    print("\n================================================================================")
    print("                    CONVERSATION MULTIVERSE TREE (DAG)                         ")
    print("================================================================================\n")

    def print_node(cid: str, prefix: str = "", is_last: bool = True, is_root: bool = False):
        info = summaries.get(cid, {})
        title = info.get("title") or info.get("preview") or "(untitled)"
        step_count = info.get("step_count") or 0
        lineage = lineage_map.get(cid)

        branch_tag = f" [{lineage['branch_name']}]" if lineage and lineage.get("branch_name") else ""
        fork_step_tag = f" [Fork @ Step {lineage['fork_step']}]" if lineage and "fork_step" in lineage else ""
        intervene_tag = f" ({lineage['intervention_type']})" if lineage and lineage.get("intervention_type") else ""

        if is_root:
            connector = "* "
            child_prefix = "  "
            print(f"{connector}{cid} (Root, {step_count} steps){branch_tag}: \"{title}\"")
        else:
            connector = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            print(f"{prefix}{connector}{fork_step_tag} {cid} ({step_count} steps){branch_tag}{intervene_tag}: \"{title}\"")

        node_children = children.get(cid, [])
        for i, child_id in enumerate(node_children):
            print_node(child_id, child_prefix, is_last=(i == len(node_children) - 1), is_root=False)

    for i, root_id in enumerate(roots):
        print_node(root_id, "", is_last=(i == len(roots) - 1), is_root=True)
        if i < len(roots) - 1:
            print()

    fork_count = sum(len(c) for c in children.values())
    print("\n--------------------------------------------------------------------------------")
    print(f"Total Conversations: {len(all_conv_ids)} ({len(roots)} Root(s), {fork_count} Fork(s))")
    print("================================================================================\n")


def list_conversation_branches(base_dir: str) -> None:
    """Lists all forked branches and their parent lineage in tabular format."""
    summary_db_path = os.path.join(base_dir, "conversation_summaries.db")
    if not os.path.exists(summary_db_path):
        print("No conversation_summaries.db found.")
        return

    with open_database(summary_db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "conversation_lineage" not in tables:
            print("No conversation_lineage table found. No forked branches have been created yet.")
            return

        rows = cur.execute("SELECT * FROM conversation_lineage ORDER BY created_at DESC").fetchall()
        if not rows:
            print("No forked branches found.")
            return

        print(f"\n{'Branch Name':<22} {'Fork Step':<11} {'Fork ID':<38} {'Parent ID':<38} {'Intervention'}")
        print("-" * 125)
        for r in rows:
            bname = r["branch_name"] or "branch"
            step_str = f"Step {r['fork_step']}"
            fid = r["fork_id"]
            pid = r["parent_id"]
            itype = r["intervention_type"] or "-"
            print(f"{bname:<22} {step_str:<11} {fid:<38} {pid:<38} {itype}")
        print()


def overlaps(first: str, second: str) -> bool:
    """Whether two folders are the same, or one holds the other, once links are followed."""
    a, b = os.path.realpath(first).rstrip(os.sep), os.path.realpath(second).rstrip(os.sep)
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


def refuse_overlapping_out_dir(raw_source: str, raw_dest: str) -> None:
    """
    A copy into the source would copy itself again at every level, and a copy into a folder above the source writes
    beside the original and then changes the original. Both stop here, before anything is copied.
    """
    if overlaps(raw_source, raw_dest):
        print_standout_box([f"Error: --out-dir must be a folder outside {raw_source}, and must not hold it. Nothing was copied."],
                           border_char="!", file=sys.stderr)
        sys.exit(1)


def refuse_if_open_or_exit(base_dir: str, conv_id: str, dry_run: bool) -> None:
    """A copy taken while agy writes the session can mix states, so --out-dir also waits for the session to close."""
    if dry_run:
        return
    try:
        refuse_if_open(base_dir, conv_id)
    except SessionInUse as exc:
        print_standout_box([f"Error: {exc}"], border_char="!", file=sys.stderr)
        sys.exit(1)


class ArgumentParser(argparse.ArgumentParser):
    """argparse takes a value such as "--verbose" for an option. The error then says how to write it as a value."""

    def error(self, message: str):
        match = re.fullmatch(r"argument (\S+): expected one argument", message)
        if match:
            first = match.group(1).split("/")[0]
            message += f'. If the value starts with "-", write it as {first}=VALUE.'
        super().error(message)


def main():
    parser = ArgumentParser(
        description="Search conversation steps or rewind Antigravity conversation state."
    )
    parser.add_argument(
        "query_or_step",
        nargs="?",
        help="Step number to rewind to (e.g. 4), or a string to search (e.g. '4+4')."
    )
    parser.add_argument(
        "--dir", "-d",
        default=".",
        help="Path to source .gemini / antigravity-cli directory (default: current directory)."
    )
    parser.add_argument(
        "--conv", "-c",
        help="Conversation UUID (auto-detected if only one conversation exists)."
    )
    parser.add_argument(
        "--out-dir", "-o",
        dest="out_dir",
        help="Destination directory to save the rewound .gemini state (default: modify --dir in-place)."
    )
    parser.add_argument(
        "--parser-output",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for ACTF pipeline artifacts (default: {DEFAULT_OUTPUT_DIR})."
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all conversation steps with their previews."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="When used with --list, display full untruncated text for each step."
    )
    parser.add_argument(
        "--show", "--show-step", "--inspect",
        dest="show_step",
        type=int,
        metavar="STEP",
        help="Pretty-print detailed, untruncated content and metadata for a specific step index."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be modified without executing deletions."
    )
    parser.add_argument(
        "--sync", "-s",
        action="store_true",
        help="Force re-running the optional ACTF parser (cli.py) even if cached results are up-to-date."
    )
    # Intervention arguments
    parser.add_argument(
        "--replace-old",
        help="Substring in the tool result to be replaced (for intervene mode on read/command/write tool calls: view_file, run_command, write_to_file, etc.)."
    )
    parser.add_argument(
        "--replace-new",
        help="Replacement substring to inject into the tool result."
    )
    parser.add_argument(
        "--replace-text",
        help="Replacement content string to inject into the tool result. If --replace-old is omitted, replaces the full observation body."
    )
    parser.add_argument(
        "--replace-file",
        help="Path to a file containing replacement content to inject into the tool result."
    )
    # Category C & D error simulation arguments
    parser.add_argument(
        "--simulate-error",
        nargs="?",
        const="",
        help="Simulate tool error: for Category D (read_url_content) web fetch error (default: 404); for Category C (run_command) process exit error (default exit code: 1)."
    )
    parser.add_argument(
        "--error-output",
        help="For Category C (run_command) with --simulate-error: simulated stdout/stderr error output string or path to error file."
    )
    parser.add_argument(
        "--replace-web-content",
        help="For Category D (read_url_content): replace the rendered Markdown in .system_generated/steps/<idx>/content.md directly (pass string or file path)."
    )
    # Category E arguments
    parser.add_argument(
        "--choice",
        help="For Category E (ask_question): 1-based option index to select (e.g. '1', '2', or '1=2,2=1' for multi-questions)."
    )
    parser.add_argument(
        "--write-in",
        help="For Category E (ask_question): free-form write-in response string."
    )
    # Category F arguments
    parser.add_argument(
        "--subagent-exit",
        choices=["crash", "complete", "keep-alive"],
        default=None,
        help="For Category F (subagent_report): lifecycle exit behavior when rewinding to a subagent report: 'crash' (default, appends crash trailer, emits platform termination notice, marks child KILLED), 'complete' (marks child KILLED with task complete sign-off), 'keep-alive' (keeps child status as ALIVE without synthetic exit notices)."
    )
    parser.add_argument(
        "--subagent-error-msg",
        help="For Category F (subagent_report): custom error message when --subagent-exit is 'crash'."
    )
    parser.add_argument(
        "--child-step",
        type=int,
        default=None,
        help="For Category F (subagent_report): override cutoff step index for child subagent (auto-detected by default from protobuf field 114 / message artifact)."
    )
    # Category G arguments
    parser.add_argument(
        "--task-status",
        help="For Category G (manage_task / task_notification): override background task status (e.g. 'running', 'finished', 'failed', 'cancelled')."
    )
    parser.add_argument(
        "--task-exit-code",
        type=int,
        default=None,
        help="For Category G (manage_task / task_notification): override process exit code for background task."
    )
    parser.add_argument(
        "--task-output", "--task-log",
        dest="task_output",
        action="append",
        help="For background tasks (manage_task / schedule / run_command): stdout/stderr output string or path to output file. Can be specified universally (e.g. --task-output \"\") or per-task (e.g. --task-output task-2=\"\" --task-output task-4=\"partial log\")."
    )
    parser.add_argument(
        "--keep-task-log",
        action="store_true",
        help="For background tasks: preserve the existing tasks/task-*.log file as-is when rewinding before task completion."
    )
    parser.add_argument(
        "--before-response",
        action="store_true",
        help="Rewind to immediately before the target model response or tool call step, preserving prior context and arming the session for model regeneration."
    )
    parser.add_argument(
        "--tui", "-i", "--interactive",
        action="store_true",
        help="Launch the interactive terminal UI (TUI visual scrubber) for step-by-step navigation and rewinding."
    )
    # Fork / Multiverse Branching arguments
    parser.add_argument(
        "--fork", "-b", "--branch",
        nargs="?",
        const="branch",
        default=None,
        help="Create a non-destructive conversation fork/branch at the target step instead of modifying the parent conversation in place. Optional value specifies branch name/label (default: 'branch')."
    )
    parser.add_argument(
        "--tree", "-t", "--lineage",
        action="store_true",
        help="Display the conversation multiverse tree (DAG showing parent conversations and their forked branches)."
    )
    parser.add_argument(
        "--list-branches", "--branches",
        action="store_true",
        help="List all forked conversation branches and their parent lineage."
    )
    # Kickstart cleanup arguments
    parser.add_argument(
        "--cleanup", "--clean-kickstart",
        dest="cleanup_kickstart",
        action="store_true",
        help="Remove temporary kickstart prompt step(s) from SQLite and transcripts, shifting subsequent step indices."
    )
    parser.add_argument(
        "--kickstart-token",
        default=None,
        help="Token the kickstart prompt was made of (default: the tokens the proxy strips, which are the one in "
             "~/.kickstart_token and AGY_KICKSTART_TOKEN, or '__AGY_KICKSTART__' when that is not set)."
    )

    args = parser.parse_args()

    base_dir = resolve_base_dir(args.dir)

    if getattr(args, "tree", False):
        render_lineage_tree(base_dir)
        return

    if getattr(args, "list_branches", False):
        list_conversation_branches(base_dir)
        return

    conv_id = get_conversation_id(base_dir, args.conv)

    if getattr(args, "tui", False):
        try:
            from rewinding.tui import launch_tui
        except ModuleNotFoundError:
            from tui import launch_tui
        launch_tui(base_dir, conv_id, dry_run=args.dry_run)
        return

    if args.show_step is not None:
        show_step(base_dir, conv_id, args.show_step)
        return

    if args.cleanup_kickstart:
        # A blank token matches every empty prompt, which would then be deleted as a kickstart
        if args.kickstart_token is not None and not args.kickstart_token.strip():
            print_standout_box(["Error: --kickstart-token cannot be blank."], border_char="!", file=sys.stderr)
            sys.exit(1)
        raw_source = os.path.abspath(os.path.expanduser(args.dir))
        raw_dest = os.path.abspath(os.path.expanduser(args.out_dir)) if args.out_dir else raw_source
        if args.out_dir:
            refuse_overlapping_out_dir(raw_source, raw_dest)
            refuse_if_open_or_exit(base_dir, conv_id, args.dry_run)

        if raw_dest != raw_source:
            if args.dry_run:
                print(f"[DRY-RUN] Source directory: {raw_source}")
                print(f"[DRY-RUN] Destination directory: {raw_dest}")
                print(f"[DRY-RUN] Would copy conversation state from {raw_source} to {raw_dest}")
            else:
                print(f"[Copy] Copying conversation state from {raw_source} to {raw_dest}...")
                shutil.copytree(raw_source, raw_dest, dirs_exist_ok=True)
                print(f"[Copy] State copied successfully.")

        dest_base_dir = resolve_dest_base_dir(raw_source, raw_dest)
        try:
            execute_kickstart_cleanup(
                dest_base_dir,
                conv_id,
                token=args.kickstart_token,
                dry_run=args.dry_run,
                source_base_dir=base_dir
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            print_standout_box([f"Error: {exc}"], border_char="!", file=sys.stderr)
            sys.exit(1)
        return

    # If user provided a numeric step, execute rewind directly
    if args.query_or_step and not args.list:
        try:
            target_step = int(args.query_or_step)
            is_step_number = True
        except ValueError:
            is_step_number = False

        if is_step_number:
            raw_source = os.path.abspath(os.path.expanduser(args.dir))
            raw_dest = os.path.abspath(os.path.expanduser(args.out_dir)) if args.out_dir else raw_source

            if getattr(args, "fork", None) is not None and args.out_dir:
                print_standout_box(
                    ["Error: --fork and --out-dir cannot be used together. A fork is always created beside the original."],
                    border_char="!", file=sys.stderr
                )
                sys.exit(1)
            if args.out_dir:
                refuse_overlapping_out_dir(raw_source, raw_dest)
                refuse_if_open_or_exit(base_dir, conv_id, args.dry_run)

            # Step validation: verify step exists and belongs to either prompt or an intervenable tool call
            try:
                category, detail = detect_step_info(base_dir, conv_id, target_step)
            except Exception as e:
                print(f"Error validating step {target_step}: {e}", file=sys.stderr)
                sys.exit(1)

            if getattr(args, "before_response", False):
                if category.startswith("tool_call_") or category == "model_response":
                    category = "model_response"

            if category not in ("prompt", "model_response", "tool_call_read", "tool_call_command", "tool_call_write", "tool_call_web", "tool_call_inquiry", "subagent_report", "tool_call_task", "task_notification"):
                if category == "tool_call_other":
                    desc = f"Tool Call for '{detail}'"
                elif category == "tool_result":
                    desc = "Tool Result"
                elif category == "system_message":
                    desc = "Platform System Message"
                else:
                    desc = f"Step Type ({category})"

                error_msg = (
                    f"Error: Step {target_step} is a {desc}.\n"
                    f"Rewinding currently only supports:\n"
                    f"  1) Prompt (USER_INPUT)\n"
                    f"  2) Model Response (regenerate from prior context)\n"
                    f"  3) Read Tool Call ({', '.join(sorted(READ_TOOLS))})\n"
                    f"  4) Command Tool Call ({', '.join(sorted(COMMAND_TOOLS))})\n"
                    f"  5) Write Tool Call ({', '.join(sorted(WRITE_TOOLS))})\n"
                    f"  6) Web Tool Call ({', '.join(sorted(WEB_TOOLS))})\n"
                    f"  7) Inquiry Tool Call ({', '.join(sorted(INQUIRY_TOOLS))})\n"
                    f"  8) Subagent Report (Multi-agent orchestration / Category F)\n"
                    f"  9) Background Task Call ({', '.join(sorted(TASK_TOOLS))}) / Notification (Category G)\n\n"
                    f"Support for {desc} is not yet implemented."
                )
                print(error_msg, file=sys.stderr)
                sys.exit(1)

            # Strict option validation per category and tool type
            has_replace_opts = any([args.replace_old, args.replace_new, args.replace_text, args.replace_file])
            has_error_opt = args.simulate_error is not None
            has_web_opt = bool(args.replace_web_content)
            has_inquiry_opts = bool(args.choice or args.write_in)
            has_subagent_opts = bool(args.subagent_exit is not None or args.subagent_error_msg or getattr(args, "child_step", None) is not None)
            has_task_intervene_opts = bool(args.task_status or args.task_exit_code is not None)
            has_task_log_opts = bool(args.task_output is not None or getattr(args, "keep_task_log", False))

            note_files_read(args.task_output, getattr(args, "error_output", None), args.replace_web_content)
            default_output, _ = parse_task_output_spec(args.task_output)

            if default_output is not None and getattr(args, "keep_task_log", False):
                print_standout_box([
                    "Error: Cannot specify both universal --task-output and --keep-task-log simultaneously."
                ], border_char="!", file=sys.stderr)
                sys.exit(1)

            downstream_tasks = find_future_task_logs(base_dir, conv_id, target_step, category, args.simulate_error)
            # Outside task steps, only the logs of these tasks are written, so a value for any other is not used
            if category not in TASK_INTERVENTION_CATEGORIES:
                affected = {task for task, _, _ in downstream_tasks}
                for task in sorted({task for task, _ in task_output_items(args.task_output) if task} - affected):
                    print(f"[Note] --task-output {task}: this change does not write that task's log, so the value was not used.",
                          file=sys.stderr)

            if category in ("prompt", "model_response"):
                if has_replace_opts or has_error_opt or has_web_opt or has_inquiry_opts or has_subagent_opts or has_task_intervene_opts:
                    desc_name = "a Prompt (USER_INPUT)" if category == "prompt" else "a Model Response"
                    print_standout_box([
                        f"Error: Step {target_step} is {desc_name}.",
                        "Intervention options (--replace-*, --simulate-error, --replace-web-content, --choice, --write-in, --subagent-exit, --subagent-error-msg, --child-step, --task-status, --task-exit-code) cannot be used when rewinding without intervention."
                    ], border_char="!", file=sys.stderr)
                    sys.exit(1)

            if has_error_opt and detail != "read_url_content" and category != "tool_call_command":
                print(
                    f"Error: --simulate-error is only supported for 'read_url_content' and command tool steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if getattr(args, "error_output", None) and category != "tool_call_command":
                print(
                    f"Error: --error-output is only supported for command tool steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_web_opt and detail != "read_url_content":
                print(
                    f"Error: --replace-web-content is only supported for 'read_url_content' steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_inquiry_opts and detail != "ask_question":
                print(
                    f"Error: --choice and --write-in are only supported for 'ask_question' steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_subagent_opts and category != "subagent_report":
                print(
                    f"Error: --subagent-exit, --subagent-error-msg, and --child-step are only supported for subagent report steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_task_intervene_opts and category not in ("tool_call_task", "task_notification"):
                print(
                    f"Error: --task-status and --task-exit-code are only supported for background task steps (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_task_log_opts and category not in ("tool_call_task", "task_notification") and not downstream_tasks:
                print(
                    f"Error: --task-output and --keep-task-log are only supported for background task steps or when rewinding past active background tasks (got '{detail or category}').",
                    file=sys.stderr
                )
                sys.exit(1)

            if has_error_opt and has_web_opt:
                print(
                    "Error: Cannot specify both --simulate-error and --replace-web-content simultaneously.",
                    file=sys.stderr
                )
                sys.exit(1)

            if downstream_tasks:
                unresolved_tasks = find_unresolved_task_logs(downstream_tasks, args.task_output, getattr(args, "keep_task_log", False))

                if unresolved_tasks:
                    if len(unresolved_tasks) == 1:
                        tid, notif_step, log_sz = unresolved_tasks[0]
                        print_standout_box([
                            f"Error: Rewind cuts off downstream completion of background task '{tid}' (completed at Step {notif_step}).",
                            f"The log file 'tasks/{tid}.log' currently contains future completion output ({log_sz} bytes).",
                            "",
                            f"To prevent future log output from leaking into the rewound state, please explicitly specify what '{tid}.log' should contain:",
                            f"  --task-output \"\"                 Clear log to 0 bytes (task was still in progress/silent)",
                            f"  --task-output \"partial log...\"   Provide partial output (simulate crash or intermediate progress)",
                            f"  --task-output <path_to_file>     Load log content from an external file",
                            f"  --keep-task-log                  Keep the existing log file untouched",
                        ], border_char="!", file=sys.stderr)
                    else:
                        tasks_list_str = "\n".join([f"  - '{tid}' (completed at Step {ns}, tasks/{tid}.log is {sz} bytes)" for tid, ns, sz in unresolved_tasks])
                        sample_per_task = " ".join([f'--task-output {tid}=""' for tid, _, _ in unresolved_tasks[:2]])
                        print_standout_box([
                            f"Error: Rewind cuts off downstream completion of multiple background tasks:\n{tasks_list_str}",
                            "",
                            "To prevent future log output from leaking into the rewound state, please explicitly specify what task logs should contain:",
                            "  --task-output \"\"                 Clear all task logs to 0 bytes",
                            f"  {sample_per_task}    Specify outputs per-task",
                            "  --keep-task-log                  Keep all existing task logs untouched",
                            f"  --keep-task-log --task-output {unresolved_tasks[0][0]}=\"\"  Keep logs except specified tasks",
                        ], border_char="!", file=sys.stderr)
                    sys.exit(1)

            if category in ("tool_call_read", "tool_call_command", "tool_call_write", "tool_call_web"):
                if not (has_replace_opts or has_error_opt or has_web_opt):
                    tool_desc = detail or category
                    extra_hint = ", --simulate-error, --replace-web-content" if detail == "read_url_content" else ""
                    print(
                        f"Error: Intervene mode on Step {target_step} ('{tool_desc}') requires intervention content.\n"
                        f"Please provide --replace-text, --replace-file, or --replace-old/--replace-new{extra_hint}.",
                        file=sys.stderr
                    )
                    sys.exit(1)

            if category == "tool_call_inquiry":
                if not (has_replace_opts or has_inquiry_opts):
                    print(
                        f"Error: Intervene mode on Step {target_step} ('ask_question') requires intervention content.\n"
                        "Please provide --choice, --write-in, --replace-text, --replace-file, or --replace-old/--replace-new.",
                        file=sys.stderr
                    )
                    sys.exit(1)

            if category == "subagent_report":
                exit_mode = args.subagent_exit or "crash"
                if exit_mode == "keep-alive" and not has_replace_opts:
                    print(
                        f"Error: Intervene mode on Step {target_step} ('subagent_report') with --subagent-exit keep-alive requires replacement content.\n"
                        "Please provide --replace-text, --replace-file, or --replace-old/--replace-new.",
                        file=sys.stderr
                    )
                    sys.exit(1)

            if category in ("tool_call_task", "task_notification"):
                if has_error_opt or has_web_opt or has_inquiry_opts or has_subagent_opts:
                    print(
                        "Error: --simulate-error, --replace-web-content, --choice, --write-in, and --subagent-* cannot be used when intervening on a background task step.",
                        file=sys.stderr
                    )
                    sys.exit(1)
                if not (has_task_intervene_opts or has_task_log_opts or has_replace_opts):
                    tool_desc = detail or category
                    print(
                        f"Error: Intervene mode on Step {target_step} ('{tool_desc}') requires intervention content.\n"
                        "Please provide --task-status, --task-exit-code, --task-output, --keep-task-log, --replace-text, --replace-file, or --replace-old/--replace-new.",
                        file=sys.stderr
                    )
                    sys.exit(1)

            if getattr(args, "fork", None) is not None:
                branch_name = args.fork or f"branch-step-{target_step}"
                intervention_kwargs = {}
                if category in ("tool_call_read", "tool_call_command", "tool_call_write", "tool_call_web", "tool_call_inquiry"):
                    tool_desc = detail or ("ask_question" if category == "tool_call_inquiry" else ("web_tool" if category == "tool_call_web" else ("write_tool" if category == "tool_call_write" else ("run_command" if category == "tool_call_command" else "read_tool"))))
                    intervention_kwargs = {
                        "tool_name": tool_desc,
                        "replace_old": args.replace_old,
                        "replace_new": args.replace_new,
                        "replace_text": args.replace_text,
                        "replace_file": args.replace_file,
                        "simulate_error": args.simulate_error,
                        "error_output": getattr(args, "error_output", None),
                        "replace_web_content": args.replace_web_content,
                        "choice": args.choice,
                        "write_in": args.write_in,
                    }
                elif category == "subagent_report":
                    intervention_kwargs = {
                        "sender_uuid": detail,
                        "child_step": getattr(args, "child_step", None),
                        "replace_old": args.replace_old,
                        "replace_new": args.replace_new,
                        "replace_text": args.replace_text,
                        "replace_file": args.replace_file,
                        "subagent_exit": args.subagent_exit or "crash",
                        "subagent_error_msg": args.subagent_error_msg,
                    }
                elif category in ("tool_call_task", "task_notification"):
                    intervention_kwargs = {
                        "detail": detail,
                        "task_status": args.task_status,
                        "task_exit_code": args.task_exit_code,
                        "replace_old": args.replace_old,
                        "replace_new": args.replace_new,
                        "replace_text": args.replace_text,
                        "replace_file": args.replace_file,
                    }

                try:
                    fork_cid = execute_fork(
                        base_dir=base_dir,
                        parent_conv_id=conv_id,
                        target_step=target_step,
                        branch_name=branch_name,
                        dry_run=args.dry_run,
                        arm_running=(category == "model_response"),
                        category=category,
                        intervention_kwargs=intervention_kwargs,
                        task_output=args.task_output,
                        keep_task_log=getattr(args, "keep_task_log", False)
                    )
                except (ValueError, OSError, sqlite3.Error) as exc:
                    print_standout_box([f"Error: {exc}"], border_char="!", file=sys.stderr)
                    sys.exit(1)

                if args.dry_run:
                    print_standout_box([
                        "[DRY-RUN] Fork preview complete.",
                        f"Branch Name : {branch_name}",
                        f"Fork ID     : {fork_cid}",
                        f"Parent ID   : {conv_id}",
                        f"Fork Step   : {target_step}",
                        "Parent conversation would remain completely unmodified."
                    ], border_char="*", file=sys.stderr)
                else:
                    print_standout_box([
                        "Fork created successfully!",
                        f"Branch Name : {branch_name}",
                        f"Fork ID     : {fork_cid}",
                        f"Parent ID   : {conv_id}",
                        f"Fork Step   : {target_step}",
                        "",
                        "Parent conversation remains untouched.",
                        "To interact with this branch in Antigravity:",
                        f"  {resume_command(base_dir, fork_cid)}"
                    ], border_char="*", file=sys.stderr)
                return

            if raw_dest != raw_source:
                if args.dry_run:
                    print(f"[DRY-RUN] Source directory: {raw_source}")
                    print(f"[DRY-RUN] Destination directory: {raw_dest}")
                    print(f"[DRY-RUN] Would copy conversation state from {raw_source} to {raw_dest}")
                else:
                    print(f"[Copy] Copying conversation state from {raw_source} to {raw_dest}...")
                    shutil.copytree(raw_source, raw_dest, dirs_exist_ok=True)
                    print(f"[Copy] State copied successfully.")

            dest_base_dir = resolve_dest_base_dir(raw_source, raw_dest)
            exec_base_dir = base_dir if (args.dry_run and raw_dest != raw_source) else dest_base_dir

            target_tid = None
            try:
                if category in ("prompt", "model_response"):
                    execute_rewind(
                        exec_base_dir,
                        conv_id,
                        target_step,
                        dry_run=args.dry_run,
                        source_base_dir=base_dir,
                        arm_running=(category == "model_response")
                    )
                elif category in ("tool_call_read", "tool_call_command", "tool_call_write", "tool_call_web", "tool_call_inquiry"):
                    execute_tool_intervene(
                        exec_base_dir,
                        conv_id,
                        target_step,
                        tool_name=detail or ("ask_question" if category == "tool_call_inquiry" else ("web_tool" if category == "tool_call_web" else ("write_tool" if category == "tool_call_write" else ("run_command" if category == "tool_call_command" else "read_tool")))),
                        replace_old=args.replace_old,
                        replace_new=args.replace_new,
                        replace_text=args.replace_text,
                        replace_file=args.replace_file,
                        simulate_error=args.simulate_error,
                        error_output=getattr(args, "error_output", None),
                        replace_web_content=args.replace_web_content,
                        choice=args.choice,
                        write_in=args.write_in,
                        dry_run=args.dry_run,
                        source_base_dir=base_dir
                    )
                elif category == "subagent_report":
                    execute_subagent_intervene(
                        exec_base_dir,
                        conv_id,
                        target_step,
                        sender_uuid=detail,
                        child_step=getattr(args, "child_step", None),
                        replace_old=args.replace_old,
                        replace_new=args.replace_new,
                        replace_text=args.replace_text,
                        replace_file=args.replace_file,
                        subagent_exit=args.subagent_exit or "crash",
                        subagent_error_msg=args.subagent_error_msg,
                        dry_run=args.dry_run,
                        source_base_dir=base_dir
                    )
                elif category in ("tool_call_task", "task_notification"):
                    target_tid = execute_task_intervene(
                        exec_base_dir,
                        conv_id,
                        target_step,
                        category=category,
                        detail=detail,
                        task_status=args.task_status,
                        task_exit_code=args.task_exit_code,
                        task_output=args.task_output,
                        replace_old=args.replace_old,
                        replace_new=args.replace_new,
                        replace_text=args.replace_text,
                        replace_file=args.replace_file,
                        dry_run=args.dry_run,
                        source_base_dir=base_dir,
                        keep_task_log=getattr(args, "keep_task_log", False)
                    )
            except (ValueError, OSError, sqlite3.Error) as exc:
                print_standout_box([f"Error: {exc}"], border_char="!", file=sys.stderr)
                sys.exit(1)

            write_future_task_logs(exec_base_dir, conv_id, downstream_tasks, args.task_output,
                                   skip_task=target_tid, dry_run=args.dry_run)
            return

    # The ACTF parser is optional, and without it the transcripts are the source for listing and searching
    events = None
    if os.path.isfile(CLI_PATH):
        try:
            events_path = sync_pipeline(base_dir, conv_id, args.parser_output, force=args.sync)
            events = load_events(events_path)
        except Exception as exc:
            print(f"[Warning] Failed to load parsed events from pipeline: {exc}", file=sys.stderr)
    elif args.sync:
        print("[Note] --sync has no effect without the optional ACTF parser (cli.py).", file=sys.stderr)

    if args.list:
        if events:
            list_events(events, conv_id, full=args.full, base_dir=base_dir)
        else:
            # Fallback to raw transcript if available
            raw_steps = load_transcript_fallback(base_dir, conv_id)
            if raw_steps:
                fallback_events = transcript_to_events(raw_steps)
                list_events(fallback_events, conv_id, full=args.full, base_dir=base_dir)
            else:
                print("No steps found to list.")
        return

    if not args.query_or_step:
        parser.print_help()
        return

    # Text search
    if events:
        search_events(events, args.query_or_step, conv_id=conv_id, base_dir=base_dir)
    else:
        raw_steps = load_transcript_fallback(base_dir, conv_id)
        if raw_steps:
            query_lower = args.query_or_step.lower()
            matches = [
                (s.get("step_index"), s.get("type", "UNKNOWN"), s.get("content", ""))
                for s in raw_steps if query_lower in s.get("content", "").lower()
            ]
            if matches:
                print(f"Found {len(matches)} matching step(s) for query: '{args.query_or_step}':\n")
                for s_idx, s_type, s_content in matches:
                    if isinstance(s_idx, int):
                        print(f"  Step {s_idx:2d} [{step_label(base_dir, conv_id, s_idx)}]: {clean_preview(s_content)}")
                    else:
                        print(f"  [Timeline] (non-rewindable): {clean_preview(s_content)}")
                numbered = [s_idx for s_idx, _, _ in matches if isinstance(s_idx, int)]
                if numbered:
                    print("\nTo rewind to before any step, rerun with its step number, for example:")
                    print(f"  {command_prefix(base_dir, conv_id)} {numbered[0]}\n")
            else:
                print(f"No steps found matching query: '{args.query_or_step}'")
        else:
            print("No events or transcript logs available for searching.")


if __name__ == "__main__":
    main()
