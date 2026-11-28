# Antigravity Rewind (AGY Rewind)

Forensic Rewind and Counterfactual Causal Intervention Tool for Google Antigravity Sessions.

## Overview

Antigravity Rewind edits a Google Antigravity (`agy`) session on disk, so that the agent can be resumed from an earlier point, or from a changed past. It provides two operations:

1. **Rewind**: roll the session back to before a prompt or a model response, so the model produces a new trajectory from the same context.
2. **Intervention**: change what the agent was told at a step, such as a tool result, a command's exit code, a subagent's report or a background task's notification, and discard every step after it, so you can see how the agent acts on the changed observation.

Either operation can change the session in place, change a copy in another folder (`--out-dir`), or create a fork: a new conversation beside the original, which stays untouched (`--fork`).

## Before You Start

- **Changes in place cannot be undone.** Use `--fork` or `--out-dir` to keep the original, and add `--dry-run` to any command to see what it would do without writing anything.
- **Close the session in agy first.** agy locks a session while it has it open, and a change is refused while that lock is held, so that agy cannot overwrite it. Reading, dry runs and forks still work while the session is open.
- **Only the agent's recorded state changes.** Files the agent wrote in your workspace stay as they are (see Limitations).

## Installation & Requirements

Requires Python 3.10 or higher on Linux. The tool uses only the standard library. Run it from the repository with `python3 Antigravity_Rewind.py`, or install it to get an `agy-rewind` command:
```bash
pip install -e .
```
For running the tests:
```bash
pip install pytest hypothesis
```

## Finding a Session

agy keeps its sessions under `~/.gemini/antigravity-cli`. Pass that folder, or the folder that holds it, with `-d`, and the conversation's ID with `-c`. If the folder holds only one conversation, `-c` can be left out; if it holds several, the command lists them with their step counts and titles:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli --list
```
Every example below uses `-d ~/.gemini/antigravity-cli -c <conversation_id>`. Each command prints the exact command lines to use next, with the session already filled in.

## Looking at a Session

List every step, or search the steps for text:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> --list
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> --list --full
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> "text to find"
```
Show one step in full: its kind, time, tool arguments, the agent's thinking, its text, the files that belong to it, and the commands that can change it:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> --show-step 3
```

## What Each Kind of Step Allows

Every command takes a step number. What it does depends on the kind of step, which the tool reads from the session's database:

| Step | Command | Result |
| :--- | :--- | :--- |
| Prompt | `<step>` | Removes the prompt and everything after it. The session waits for a new prompt. |
| Model response | `<step>` | Removes the response and everything after it, so the model answers the same context again. |
| Tool call | `<step> --before-response` | Removes the call and everything after it, so the model decides again. |
| Tool call | `<step>` with an intervention option | Keeps the call, changes its result, removes everything after the result. |
| Subagent report | `<step>` with `--subagent-exit` and/or a replacement | Changes the report, removes everything after it. |
| Task notification | `<step>` with `--task-status` and/or a replacement | Changes the notification, removes everything after it. |
| Tool result | refused | Target the tool call before it. |
| Other system message | refused | |
| Subagent management call, such as `invoke_subagent` | refused | Its result cannot be changed. |

A rewind before a response, and every intervention, mark the session as running, so the model continues from the changed point once resumed. A rewind to a prompt leaves the session idle.

### Rewind Before a User Prompt
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 0
```

### Rewind Before a Model Response (Regeneration)
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 1
```

### Rewind Before a Tool Call Decision
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --before-response
```

## Interventions

Target the tool call step, not the tool result that follows it.

### Changing a Tool Result (file reads and writes, commands, web pages, searches)

Replace part of the result:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --replace-old "original string" --replace-new "modified string"
```
Replace the whole result, with text or with a file's contents:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --replace-text "new result"
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --replace-file new_result.txt
```
- The search looks only in the result's text, not in the step's metadata or the tool call's arguments. A file view's line numbers are handled, so the search text can span lines.
- If the text to find is not there, or the new text is empty, the command stops with an error and changes nothing. Many real results keep no text in the database (about two in three `read_file` results); those cannot be changed, and the command says so.
- A step can make several tool calls at once, with one result step per call. An intervention changes the first call's result and keeps the others.
- Changing the result of a file write does not touch the file on disk.

### Simulating a Command Error

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --simulate-error 1 --error-output "Permission denied"
```
- `--simulate-error` alone gives exit code 1. A number sets the exit code, `"2: message"` sets both, and other text becomes the output with exit code 1, or 127 if it says "command not found". `--error-output` sets the output, as text or from a file.
- The result is worded the way the session's own results are. If the command had started a background task, it becomes a finished result, and that task's log and messages are removed, because the task never ran.

### Changing a Web Fetch (read_url_content)

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 7 --simulate-error 404
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 7 --replace-web-content new_page.md
```
- `--simulate-error` takes a status code (default 404) or an error message, and removes the saved page.
- `--replace-web-content` writes the saved page (`content.md`) and also replaces the page inside the stored result, which is what the agent reads. A result that does not hold the saved page is left as it is, with a note; use `--replace-text` to change it.

### Answering a Question Differently (ask_question)

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 9 --choice 2
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 9 --choice 1=2,2=1,3
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 9 --write-in "my own answer"
```
- A choice is an option's number (from 1) or its label. With several questions, give `question=choice` pairs; a question that allows several options takes them separated by commas, as in `2=1,3`.
- `--write-in` takes free text; with several questions, give `1="first answer" 2="second answer"`.
- A question number that does not exist, or a choice that is out of range, stops the command.

### Changing a Subagent's Report

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 15 --subagent-exit crash --subagent-error-msg "out of memory"
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 15 --subagent-exit complete
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 15 --subagent-exit keep-alive --replace-old "tests pass" --replace-new "tests fail"
```
- `crash` (the default) adds a fatal error to the report, adds the platform's notice that the subagent died, and marks the subagent as killed. `complete` adds a completion notice and marks it as finished. `keep-alive` adds nothing and leaves the subagent alive, so it needs a replacement.
- The report can be changed with `--replace-old/--replace-new`, `--replace-text` or `--replace-file`. Only the report itself changes: text that merely matches it elsewhere, such as in timestamps or IDs, stays.
- The subagent's own history is cut back to the step that sent the report, and its record of sending it gets the new report too, without the exit notice. Nothing else the subagent saw changes. If the report does not say which step of the subagent sent it, the command asks for `--child-step`.

### Changing a Background Task

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 17 --task-status failed --task-exit-code 2
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 11 --task-status running
```
- Works on a `manage_task` call or on a task's notification. `--task-status` takes `running`, `finished`, `failed` or `cancelled`; `--task-exit-code` sets the code. `--replace-old/--replace-new`, `--replace-text` and `--replace-file` work too.
- These change what the agent was told, not the task's log. If the log then disagrees with the notification, the command says so; set the log with `--task-output` (below).

## Background Task Logs

A task log holds the task's final output, even when you rewind to before it finished. The tool has no record of how the log looked at an earlier step, so it stops and asks you to decide what the log should contain:
```bash
# Empty the logs, as if the tasks had printed nothing yet
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 5 --task-output ""
# Provide content for one task, as text or from a file
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 5 --task-output task-2="partial output"
# Keep the logs as they are
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 5 --keep-task-log
```
- Give one `--task-output` per task, or one without a task for all of them. `--keep-task-log` keeps every log except those given with `--task-output task-N=...`; it cannot be combined with a value for all tasks.
- A value for a task that this change does not write, such as a typo, gets a note.
- These options change only the logs, not what the agent was told. To change a task's reported status, use `--task-status` or `--task-exit-code`.

## What Else a Change Updates

A session's state is spread over many files, and every change keeps them in agreement:
- the step database and its per-turn metadata, and the session's entry in `conversation_summaries.db`;
- both transcripts and their chunk folders, which keep damaged bytes, such as a line cut off by agy stopping part way, as they are;
- `history.jsonl`, losing the entries of discarded prompts and commands, but never the entry of a prompt that stays;
- the step output folders, task logs, and the records of subagents started after the cut;
- the messages folder. A message from a subagent or task that was sent before the cut, but delivered by a discarded step, is put back to be delivered again, as it was waiting at that point. Messages written after the cut are removed;
- the session's lock file and agy's summary cache, so that agy reads the changed state.

## Forks

A fork takes the same options as a change in place, except `--out-dir`, because a fork is always created beside the original. The original conversation is not changed:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 3 --replace-text "new result" --fork my-branch
```
- The fork gets a new conversation ID, which replaces the original's ID throughout its data. It also gets its own copy of every subagent its remaining steps refer to, so changing or resuming the fork cannot affect the original subagents. Links inside the copied folders become copies of what they pointed to.
- A fork at a subagent's report stops with an error if that subagent's database is missing. If a fork fails, everything it created is removed.
- A fork can be made while agy has the original open.

To see forks and their lineage:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli --tree
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli --list-branches
```

## Changing a Copy Instead (--out-dir)

```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> 1 -o /tmp/experiment_session
```
- The whole folder given with `-d` is copied, then the copy is changed.
- The destination must be outside the folder given with `-d`, and must not hold it, or the command stops before copying. The session must not be open in agy.
- To resume the copy, it has to sit at `<home>/.gemini/antigravity-cli` with agy's login files; the command prints what to run.

## Resuming the Rewound Session

Resume with:
```bash
agy --conversation <conversation_id>
```

A resumed session does not continue by itself, even after a change that marks it as running: agy resets the status and waits, so the model only continues once it receives a prompt (tested with agy 1.5.2). That prompt becomes a new step, followed by a system notice that the subagents and background tasks were stopped.

### Kickstart Without Changing the Result

To keep that prompt from influencing the model, `src/rewinding/interceptor.py` is a mitmproxy addon that removes a kickstart prompt, and the notice after it, from the requests agy sends. Start it, and point agy at it:
```bash
mitmdump -s src/rewinding/interceptor.py -p 8080
export HTTPS_PROXY="http://127.0.0.1:8080" HTTP_PROXY="http://127.0.0.1:8080"
export SSL_CERT_FILE="$HOME/.mitmproxy/mitmproxy-ca-cert.pem"
```
The token is `__AGY_KICKSTART__` unless the `AGY_KICKSTART_TOKEN` environment variable sets another, and the proxy also removes the token saved in `~/.kickstart_token`. Send a prompt that is exactly a token and nothing else; a prompt that only contains a token reaches the model as usual.

Afterwards, remove the kickstart prompt and its notice from the session. The steps after them are renumbered, along with every reference to their folders. The command looks for the same tokens as the proxy, or only for the one named with `--kickstart-token`:
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> --cleanup
```

agy finds its data under `$HOME/.gemini/antigravity-cli`, so `HOME` is what points it at another location:
```bash
HOME="/path/to/other/home" agy --conversation <conversation_id>
```

## Interactive Terminal Scrubber (TUI)

Launch the keyboard-driven visual timeline scrubber (needs a window of at least 60x12):
```bash
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> --tui
# or with short flag
python3 Antigravity_Rewind.py -d ~/.gemini/antigravity-cli -c <conversation_id> -i
```
- Up/Down or j/k: Scrub between historical steps
- PageUp/PageDown: Scroll right-hand inspector view
- B: Rewind before a response or tool call (keeps the prior context, in place)
- R: Rewind to a prompt, response or tool call (deletes it and everything after it, in place)
- I: Intervene on a tool call or task notification (asks for the text to find and its replacement, in place)
- F: Fork at the selected step, leaving the original untouched. On tool calls, task notifications, and subagent reports it asks for text that replaces the whole result
- D: Toggle dry-run mode, where a popup shows what would change
- Q: Quit

The keys follow the same rules as the command line, and refuse the same steps. If a background task's log holds output from steps being discarded, R, B, I, and F ask whether to clear those logs; answering no cancels the action. For other log content, and for subagent exits, use the command line.

The text box accepts one line of plain ASCII, and typing anything else cancels the action. For multi-line or non-ASCII text, use `--replace-text` or `--replace-file` on the command line.

## Option Values

- `--task-output`, `--error-output` and `--replace-web-content` take text or a file: a value that names an existing file stands for the file's contents, and the command says which file it read. A file that cannot be read as text is refused. Other text options, such as `--replace-text`, are always used as written; use `--replace-file` to read a replacement from a file.
- A value that starts with `-` and has no space in it, such as a command flag, would be read as an option, so join it to its option with `=`: `--replace-old=--verbose --replace-new=--quiet`.

## Limitations

- Workspace files are not restored. Only the agent's recorded state changes, so files it wrote stay on disk.
- Only the first call's result can be changed when a step makes several calls.
- Results of subagent management tools such as invoke_subagent cannot be changed.
- Many real results keep no text in the database, for example about two in three `read_file` results. These cannot be changed, and the command stops with an error.
- A message put back by a rewind is written the way agy marks a message waiting to be delivered, but agy delivering it on resume has not yet been checked end to end.
- Step types, Protobuf field numbers and file layouts are reverse-engineered from agy 1.5, so an Antigravity update could change them.

## Optional ACTF Parser

`--list` and text search read the session transcripts. If the ACTF parser (`cli.py`) is placed beside the `rewinding` package, they use its parsed events instead. It is not part of this repository and is not required.

## Running Tests

Run the full pytest test suite from the repository root:
```bash
pytest
```
To skip the tests that drive the TUI in a real pseudo-terminal, which take about 20 seconds:
```bash
pytest -m "not slow"
```
