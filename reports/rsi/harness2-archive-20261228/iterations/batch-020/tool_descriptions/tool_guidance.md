- `str_replace_editor` accepts `view`, `create` and `str_replace` only. It has no
  `view_range` parameter: passing one always errors, and retrying the identical call always
  errors again. To read a range, use bash: `grep -n pattern file` to find lines, then
  `sed -n 'A,Bp' file` (cap the window at about 100 lines).
- A `view` call returns the entire file. In these repos the relevant modules often run
  700-1200 lines; one whole-file view can consume most of the remaining context. Locate
  first, then read a narrow range via bash.
- Viewing a repo root returns an enormous listing; `ls` the specific subdirectory instead.
- Keep output small: pipe long command output through `head -n 40` or `tail -n 40`, run
  pytest without `-v`, and never dump a full log or traceback into context.
