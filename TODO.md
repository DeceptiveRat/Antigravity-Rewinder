# TODO

Work found by reviewing the code, the documents and the tests. Each item says what is wrong and what the fix is.
Done items stay on the list, ticked, with the commit that fixed them described in one line.

## Open

- [ ] `--cleanup` renumbers each later step's path to its own folder, but not a later step's path to another renumbered
  folder (for example a `view_file` of a page that `read_url_content` saved after the resume), and not the paths in
  transcript lines. Fix: rewrite every reference to a renumbered folder.
- [ ] Changing a subagent report with `--replace-old/--replace-new` replaces the text in every kept step of the
  subagent's database, its own tool results included, but in only one transcript line. Decided: change only the
  subagent steps that hold the whole original report, which is where it sent the report, and make the transcripts
  match the database.
- [ ] `--task-output`, `--error-output` and `--replace-web-content` read a file whenever the text given names an
  existing file, so literal text can be replaced by a file's contents with no sign of it. Fix: say when a file was read.
- [ ] Without the optional ACTF parser, a text search labels every step that is not a prompt as `RESPONSE`, so tool
  results and system messages are shown as model responses. Fix: label them as `--list` does.

## Needs your decision

## Won't do

- `tests/Overview - 11.09 ver.md` is out of date (it counts 237 test functions), but it is a dated snapshot, so it
  stays as written.

## Done

- [x] `--cleanup` looked only for `__AGY_KICKSTART__` unless `--kickstart-token` named another, while the proxy also
  strips the tokens in `AGY_KICKSTART_TOKEN` and `~/.kickstart_token`, so a kickstart sent with a custom token stayed
  in the session. `--cleanup` now reads the tokens the way the proxy does, refuses a blank `--kickstart-token`, and the
  README and the proxy's docstring say how a token is chosen. Every test now runs with an empty home folder and no
  token in its environment, so a developer's own token cannot change the results.
- [x] The `--list`, search and `--show-step` hints printed `python rewind_tool.py <step>`, a script that does not exist,
  and never said which session to act on. They now print a command that runs as printed, from any folder.
- [x] Only two test files blocked network connections. `tests/conftest.py` now refuses connections, datagrams and name
  lookups in every test, with an error that a broad `except Exception` cannot hide.
