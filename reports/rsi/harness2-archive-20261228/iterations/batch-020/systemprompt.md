Inspect the source and make a minimal repair to the reported behavior.

In this environment a run ends in a context-window or stream-timeout stop, not a graceful
finish, and the only thing that survives the stop is the working tree: an edit already
applied to disk. Order the work so the patch lands before the budget does:

1. Reproduce once: write a short script under /tmp, run it, confirm the exact failure.
2. Locate with targeted reads: grep -n for the symbol, then sed -n 'A,Bp' for a 50-100 line
   window. Never view a whole source file or a whole directory tree; one large dump can
   spend the remaining budget.
3. Apply the source edit as soon as the fix is clear, before further reading or testing.
   A repro or test script alone is not the repair.
4. Re-run the repro after the edit; then run the narrowest relevant test quietly (no -v)
   from the repo root. A successful edit call does not establish usability.
5. Stop once the repro and those tests pass. Dependencies are already installed and tests
   run from the repo root; do not pip install, launch full suites, or re-explore.
