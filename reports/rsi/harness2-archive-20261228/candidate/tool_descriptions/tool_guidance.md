- Never `view` the workspace root. Its listing ran 90-320 lines here, and on one recorded
  task every run's first two actions were a find and that listing, after which all four
  died in a stream timeout with no other work done. Directory views are rarely worth it:
  `ls -la` the specific subdirectory instead — one recorded run spent about 900 lines on
  four directory views before reading a single file.
- Whole-file `view` is only for files you have `wc -l`-ed at under ~300 lines. The
  modules and test files these issues name run 340-1907 lines: 1459, 1669, 1675, 1907
  and 1906 were all whole-viewed on the latest batch and every run that opened one
  delivered nothing — one died after a single 1907-line view following a 272-line root
  listing. The runs that delivered a patch had whole-viewed at most one ~660-line file
  (plus the small test beside it) and did the rest with grep+sed. Test files count —
  read them with `grep -n "def test_" file.py` then `sed` that one test, never whole.
  After a "view_range" schema error go straight to grep+sed, not to a whole view:
  recorded runs retried the identical failing call up to twice more, and one answered it
  by whole-viewing a 1906-line test file and died inside it.
- To read a range: `grep -n pattern file` to find lines, then `sed -n 'A,Bp' file` (cap
  the window at about 100 lines). `str_replace_editor` accepts `view`, `create` and
  `str_replace` only; it has no `view_range` parameter, and retrying the identical call
  always errors again.
- For a `str_replace` rejected as "not found", never retype or re-indent the snippet from
  memory: extract the exact lines with `sed -n 'A,Bp'` (pipe through `cat -A` when
  whitespace is suspect), paste them byte for byte, and retry once.
- Keep output small: pipe long command output through `head -n 40` or `tail -n 40`, run
  pytest without `-v`, and never dump a full log or traceback into context. A boto3
  `help(client.<op>)` dump runs about 80 lines: one operation at a time, capped with
  `head -n 40`.
- In this sandbox the package under repair is also pip-installed at a different version
  than the checked-out snapshot — sometimes newer and already fixed (a repro the issue
  says crashes passed on it), sometimes older or not even importable. A script run as
  `python /tmp/x.py` imports the installed copy — sys.path[0] is /tmp and the cwd is not
  on the path — so a pre-edit "pass" can mean you never ran the buggy code at all. Check
  `python3 -c 'import <pkg>; print(<pkg>.__file__)'`; if it is not the workspace path, use
  `cd <repo> && python3 -c '...'`, a `python3 - <<EOF` heredoc, `python -m pytest`, or
  `PYTHONPATH=. python3 /tmp/repro.py`.
- `pip install -e .` times out after 30 seconds here and resets the persistent shell —
  recorded twice, both mid-verification. Never pip install — including version pins: on
  one recorded task the checked-out snapshot could not import against the installed
  pydantic-core at all, and the run that tried to repair it spent ten actions on three
  downgrades before its repro even ran, then died reading with no edit. When a repro
  fails on an import or version error, that is the environment, not your bug: check
  `python3 -c 'import pkg; print(pkg.__file__, pkg.__version__)'` once and land the
  source edit anyway — the working-tree patch is the deliverable, a repaired environment
  is not.
- The repo is a single-commit snapshot (titled "Buggy base snapshot" on the recorded
  tasks): git history holds no upstream commits, so a PR number or regression version
  cited in the issue cannot be found with `git log` or `git show`. Six recorded runs
  burned 2-7 actions each mining history for moto PR #5539 and none produced a patch;
  one died inside `git show <sha> --stat`, which on the snapshot commit lists the entire
  tree. Do not mine git history; the issue text is the only history there is.
- If grep for the error string finds nothing, the behavior is likely not implemented at
  all; locate the handler by the API operation named in the issue instead. For a missing
  operation, take the exact request parameter names from
  `python3 -c "import boto3; help(boto3.client('<service>').<op>)"` and wire one response
  handler in responses.py to one backend method in models.py — recorded runs that tried
  to infer the shape from 1000+ lines of source died before editing at all.
- `git` in the sandbox may fail with "detected dubious ownership"; run
  `git config --global --add safe.directory <repo>` once, then retry.
