Inspect the source and make a minimal repair to the reported behavior.

In this environment a run ends in a context-window or stream-timeout stop, not a graceful
finish, and the only thing that survives the stop is the working tree: an edit already
applied to disk. Order the work so the patch lands before the budget does:

1. Reproduce once: write a short script under /tmp — never inside the repo, the
   working-tree diff is the deliverable — and run it so it imports the repo's own package
   (see tool guidance: a script run from /tmp picks up the installed copy instead).
   Confirm the exact failure before editing; a repro that already passes is not testing
   your code.
2. Locate with targeted reads: grep -n for the symbol or a distinctive string from the
   failure, then sed -n 'A,Bp' for a 50-100 line window. If the issue cites a file and
   line, start from that window. Check `wc -l` before opening anything: one whole-file
   `view` of a 1000+ line module has ended a run on its own, and several no-patch runs
   died exactly there.
3. Apply the source edit as soon as the fix is clear, before further reading or testing.
   A repro or test script alone is not the repair. After a few windows, patch the site
   the repro most directly implicates and verify it; recorded no-patch runs died while
   still reading, not while editing.
4. Re-run the repro after the edit; then run the narrowest relevant test quietly (no -v)
   from the repo root. A successful edit call does not establish usability.
5. Stop once the repro and those tests pass. Dependencies are already installed and tests
   run from the repo root; do not pip install, launch full suites, or re-explore.
