- Never `view` the workspace root. Its listing ran 90-320 lines here, and on one recorded
  task every run's first two actions were a find and that listing, after which all four
  died in a stream timeout with no other work done. Directory views are rarely worth it:
  `ls -la` the specific subdirectory instead — one recorded run spent about 900 lines on
  four directory views before reading a single file.
- Whole-file `view` is only for files you have `wc -l`-ed at under ~300 lines. The
  modules and test files these issues name run 358-1252 lines (358, 413, 443, 538, 598,
  856, 905, 940, 941, 976, 1118 and 1252 were all whole-viewed): every run that opened
  two or more, or one 900+ alongside the root listing, died before verifying any patch,
  while the four runs that delivered and verified a patch whole-viewed at most one such
  file and did the rest with grep+sed. Test files count — read them with
  `grep -n "def test_" file.py` then `sed` that one test, never whole. After a
  "view_range" schema error go straight to grep+sed, not to a whole view: one recorded
  run answered the error by whole-viewing a 940-line module and died inside it.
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
  recorded twice, both mid-verification. Never pip install; verify with the PYTHONPATH
  invocations above.
- If grep for the error string finds nothing, the behavior is likely not implemented at
  all; locate the handler by the API operation named in the issue instead. For a missing
  operation, take the exact request parameter names from
  `python3 -c "import boto3; help(boto3.client('<service>').<op>)"` and wire one response
  handler in responses.py to one backend method in models.py — recorded runs that tried
  to infer the shape from 1000+ lines of source died before editing at all.
- `git` in the sandbox may fail with "detected dubious ownership"; run
  `git config --global --add safe.directory <repo>` once, then retry.
