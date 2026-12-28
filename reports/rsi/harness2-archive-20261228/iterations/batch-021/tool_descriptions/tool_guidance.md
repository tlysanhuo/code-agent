- `str_replace_editor` accepts `view`, `create` and `str_replace` only. It has no
  `view_range` parameter: passing one always errors, and retrying the identical call always
  errors again. The same holds for a `str_replace` rejected as "not found": re-extract the
  exact text with grep/sed — indentation must match byte for byte — and retry once;
  identical text keeps erroring. To read a range, use bash: `grep -n pattern file` to find
  lines, then `sed -n 'A,Bp' file` (cap the window at about 100 lines).
- A `view` call returns the entire file. Run `wc -l` first: source modules here run
  300-1200 lines, and single whole-file views of 1000+ line modules consumed a run's whole
  remaining context. Viewing the repo root returns an enormous listing; `ls` the specific
  subdirectory instead.
- Keep output small: pipe long command output through `head -n 40` or `tail -n 40`, run
  pytest without `-v`, and never dump a full log or traceback into context.
- In this sandbox the package under repair is also pip-installed, usually at a newer
  version than the checked-out snapshot (in the recorded moto sandbox the installed copy
  already handled filter cases the workspace snapshot rejects). A script run as
  `python /tmp/x.py` imports the installed copy — sys.path[0] is /tmp and the cwd is not
  on the path — so recorded runs re-ran a repro that had already passed before the edit
  and mistook that pass for verification. Exercise the workspace copy instead:
  `cd <repo> && python3 -c '...'`, a `python3 - <<EOF` heredoc, `python -m pytest`, or
  `PYTHONPATH=. python3 /tmp/repro.py`; when in doubt,
  `python3 -c 'import <pkg>; print(<pkg>.__file__)'` shows which copy you hit.
- If grep for the error string finds nothing, the behavior is likely not implemented at
  all; locate the handler by the API operation named in the issue instead.
- `git` in the sandbox may fail with "detected dubious ownership"; run
  `git config --global --add safe.directory <repo>` once, then retry.
