- `str_replace_editor` accepts `view`, `create` and `str_replace` only. It has no
  `view_range` parameter: passing one always errors, and retrying the identical call always
  errors again. For a `str_replace` rejected as "not found", never retype or re-indent the
  snippet from memory: extract the exact lines with `sed -n 'A,Bp'` (pipe through `cat -A`
  when whitespace is suspect), paste them byte for byte, and retry once. To read a range,
  use bash: `grep -n pattern file` to find lines, then `sed -n 'A,Bp' file` (cap the window
  at about 100 lines).
- Run `wc -l` before any `view`. Whole-file views are only for files under ~300 lines;
  source modules here run 200-2700 lines, and one view of a 900-1700-line module costs
  a third of the window — on two recorded tasks every single run opened two or three such
  views first and died CONTEXT_WINDOW_EXCEEDED with no patch. There is no exception for
  the file named in the traceback. Viewing the repo root returns an enormous listing;
  `ls` the specific subdirectory instead.
- Keep output small: pipe long command output through `head -n 40` or `tail -n 40`, run
  pytest without `-v`, and never dump a full log or traceback into context.
- In this sandbox the package under repair is also pip-installed at a different version
  than the checked-out snapshot — sometimes newer and already fixed (a repro the issue
  says crashes passed on it), sometimes older or not even importable (installed moto 4.x
  lacked mock_aws; installed pydantic raised ImportError on import). A script run as
  `python /tmp/x.py` imports the installed copy — sys.path[0] is /tmp and the cwd is not
  on the path — so a pre-edit "pass" can mean you never ran the buggy code at all. Check
  `python3 -c 'import <pkg>; print(<pkg>.__file__)'`; if it is not the workspace path, use
  `cd <repo> && python3 -c '...'`, a `python3 - <<EOF` heredoc, `python -m pytest`, or
  `PYTHONPATH=. python3 /tmp/repro.py`.
- If grep for the error string finds nothing, the behavior is likely not implemented at
  all; locate the handler by the API operation named in the issue instead. For a missing
  operation, take the exact request parameter names from
  `python3 -c "import boto3; help(boto3.client('<service>').<op>)"` and wire one response
  handler in responses.py to one backend method in models.py — recorded runs that tried
  to infer the shape from 1000+ lines of source died before editing at all.
- `git` in the sandbox may fail with "detected dubious ownership"; run
  `git config --global --add safe.directory <repo>` once, then retry.
