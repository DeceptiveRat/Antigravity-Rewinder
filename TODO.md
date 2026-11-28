# TODO

Work found by reviewing the code, the documents and the tests. Each item says what is wrong and what the fix is.
Done items stay on the list, ticked, with the commit that fixed them described in one line.

## Open

- [ ] Message files of discarded steps are removed by time: anything written up to a second before the first discarded
  step goes, so a report or notification that stays, written just before the cut, loses its message file. Fix: remove
  the files of the discarded steps by their message IDs, and by time only what was written after the cut.

## Needs your decision

- [ ] `--replace-text` and `--replace-file` on a subagent report change what the parent received, but not the
  subagent's own record of sending it, which `--replace-old/--replace-new` now changes. Should they change it too?
  It changes what a resumed subagent remembers saying, so I left it as it was.

## Won't do

- `tests/Overview - 11.09 ver.md` is out of date (it counts 237 test functions), but it is a dated snapshot, so it
  stays as written.

## Done

- [x] A rewind removed the `history.jsonl` entries written up to a second before the first discarded step, which is
  meant for a discarded prompt's entry, so rewinding before a response also removed the entry of the prompt that
  stays. The second now counts only from the first discarded prompt. The five copies of the code that read where the
  cut falls in the transcript are one function now.
- [x] A report was replaced wherever its text appeared, so a short report such as `1` also rewrote the timestamp in
  the message line, the IDs in its JSON copy, and the same text in the transcripts and in the subagent's record. A
  report now changes only where it stands as the report: a field or JSON string whose whole value is the report, or
  the text after `content=` in the message line.
- [x] A value that starts with `-` and has no space, such as `--replace-old --verbose`, was taken for an option, and the
  command stopped with "expected one argument" without saying that `--replace-old=--verbose` works. The error and the
  README now say so. Two property tests had the same problem with values they generated, and use the `=` form now.
- [x] Without the optional ACTF parser, a text search labelled every step that was not a prompt `RESPONSE`, so tool
  results, reports and system messages looked like model responses, and a transcript line without a step number
  stopped the search with a traceback. Matches are now labelled from the database, and such lines are shown.
- [x] `--task-output`, `--error-output` and `--replace-web-content` read a file whenever the text given named an
  existing file, with no sign of it, and with `--simulate-error` so did `--replace-text`, the error text itself and
  even the contents of a `--replace-file` file. Now only those three options read files, the command says which file
  it read, `--replace-web-content` expands `~` like the others, and the README explains the rule.
- [x] `--cleanup` renumbered each later step's path to its own folder, but not a step's path to another renumbered
  folder (for example a `view_file` of a page that `read_url_content` saved after the resume), and not the paths in
  transcripts, so those named a folder that now holds another step's output. Every reference now follows its folder.
- [x] In the parent's report step, the new report was written as plain text into every copy of the old one, including a
  copy stored as JSON, so a new report with quotes or line breaks (the crash and complete notices add line breaks)
  left that JSON broken. JSON copies now get the new text escaped the way the copy spells it, which also covers copies
  of any other text that `--replace-old/--replace-new` changes.
- [x] Changing a subagent report with `--replace-old/--replace-new` replaced the search text in every kept step of the
  subagent's database, its own tool results included, while the transcripts changed the step before the one that
  sent the report. Now only the step that sent it changes, only where it holds the whole report, and the database,
  transcripts and chunks agree. Copies stored as JSON stay valid JSON. A note says when that step does not hold it.
- [x] `--cleanup` looked only for `__AGY_KICKSTART__` unless `--kickstart-token` named another, while the proxy also
  strips the tokens in `AGY_KICKSTART_TOKEN` and `~/.kickstart_token`, so a kickstart sent with a custom token stayed
  in the session. `--cleanup` now reads the tokens the way the proxy does, refuses a blank `--kickstart-token`, and the
  README and the proxy's docstring say how a token is chosen. Every test now runs with an empty home folder and no
  token in its environment, so a developer's own token cannot change the results.
- [x] The `--list`, search and `--show-step` hints printed `python rewind_tool.py <step>`, a script that does not exist,
  and never said which session to act on. They now print a command that runs as printed, from any folder.
- [x] Only two test files blocked network connections. `tests/conftest.py` now refuses connections, datagrams and name
  lookups in every test, with an error that a broad `except Exception` cannot hide.
