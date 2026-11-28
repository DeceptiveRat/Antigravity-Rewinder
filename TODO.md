# TODO

Work found by reviewing the code, the documents and the tests. Each item says what is wrong and what the fix is.
Done items stay on the list, ticked, with the commit that fixed them described in one line.

## Open

- [ ] Check end to end on a copy of a real session that agy delivers a message put back by a rewind: run agy under a
  separate `HOME`, rewind into the gap between a message being sent and delivered, resume, and see it arrive. The
  marker format below comes from real sessions, but no resumed agy has been seen to act on a marker written back.


## Needs your decision

## Won't do

- `tests/Overview - 11.09 ver.md` is out of date (it counts 237 test functions), but it is a dated snapshot, so it
  stays as written.

## Done

- [x] When the transcript lacked an `ask_question` call's arguments, the questions were looked for only in the result
  step, which holds them only when it repeats the call's arguments, and the end of their JSON was found by counting
  braces, strings included. A question or label with a brace, or a result without the arguments, made `--choice` stop
  with "Could not extract 'questions'". Both steps are searched now, and the JSON decoder finds where it ends.
- [x] A fork copied each subagent's folder keeping links as links, unlike the parent's, so a link pointing into the
  original subagent by its full path let the fork's copy write into the original. Subagents are now copied the way
  the parent is, with links replaced by copies of what they point to.
- [x] A per-task `--task-output` value for a task the change does not write, such as a typo, was ignored without a
  word. Outside task steps, where the affected tasks are known before the change, such a value now gets a note.
- [x] Every change deleted `presence/<id>.lock` and edited the session even while agy had it open, so agy could
  overwrite the change or carry on from a state it never wrote. agy holds that file with `flock` while a session is
  open, so a change, a change to a subagent and an `--out-dir` copy now refuse while the lock is held. Reading, dry
  runs and forks still work, and a stale lock file goes as before.
- [x] A value of `--task-output`, `--error-output` or `--replace-web-content` naming a file that cannot be read as text,
  such as a binary log, was used as literal text, so the task logs held the file's path, with no message. Such a file
  is now refused with an error before anything changes.
- [x] A transcript whose last line was cut inside a character, as when agy stops part way through a write, stopped 10
  of 11 commands, `--list` and search with a traceback. Transcripts and `history.jsonl` are now read and written
  keeping damaged bytes as they are, as the chunk folders were. A command that rewrites the transcript ends the cut
  line, as it ends every line it keeps.
- [x] A message sent before the cut but delivered by a step after it was lost to the rewound agent, although it was
  waiting at the cut. Real sessions keep a waiting message's marker, an empty file named by its ID, in
  `messages/undelivered`, and leave it out of `read.json`. Such a message now keeps its file, gets its marker back,
  and loses its read mark, in every engine, forks and a subagent's own folder; a dry run says how many. Only messages
  a discarded step is known to have delivered go back, so none is delivered twice. A removed message now loses its
  marker too, which the tool used to leave behind.
- [x] The engines, the cleanup and the TUI loader closed their databases only on the paths they expected, so when a
  called function failed, such as on a damaged transcript or a replacement file that is not text, a database stayed
  open until garbage collection. Every connection is now opened with a context manager, and `--cleanup` reports such
  failures in the same error box as the other commands instead of a traceback. The engines' bodies moved one indent
  in, so `git diff -w` shows the real change.
- [x] `--replace-text` and `--replace-file` on a subagent report changed what the parent received, but not the
  subagent's own record of sending it. Decided: they change it too, like `--replace-old/--replace-new`, without the
  parent's exit notice. An edit that leaves the report's text as it was leaves the record alone.
- [x] When a report's or task notification's own message file was missing, the change took the first message file from
  the same sender instead, or for a notification with no known sender any task's file, and wrote the new text into it,
  rewriting a different report or notification. Only the step's own file changes now.
- [x] Files were found with glob, which read `[`, `]`, `*` and `?` in the session folder's own path as a pattern, so in
  a folder such as `sessions [old]` no conversation was found, and the chunks, messages, task logs and subagent
  records that glob lists were silently left out of a change. The folder's path is now escaped everywhere.
- [x] Rewinds and the tool and subagent changes deleted from `gen_metadata` and `executor_metadata` unconditionally,
  so on a database without one of them they stopped with "no such table", while the task change went through. All of
  them now leave out a table the database does not have.
- [x] `--out-dir` inside the source folder made the copy include itself, level after level, with a full copy at each,
  until Python's recursion limit. `--out-dir` above the source wrote the copy beside the original and then changed
  the original in place. Both are now refused before anything is copied, links included.
- [x] `--tree` stopped with a TypeError when two sessions without a parent were listed and one had no recorded
  modification time, and showed "None steps" for a session without a step count. Such sessions now sort first and
  show 0 steps.
- [x] The TUI classified each step by reading the transcript again from the start, so loading a session took time in
  the square of its length (3.3 seconds for 1,000 steps, after every action too). The transcript is now read once
  per load: 0.4 seconds for 1,000 steps, with every step classified exactly as before.
- [x] Message files were removed by time with a second of slack before the cut, so a report or notification that stays
  lost its file when it was written just before the cut, as happens when a reply follows it at once. A file that a
  kept step names by its message ID now always stays, in the session and in a subagent's own folder.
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
