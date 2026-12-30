---
name: verify-reported-behavior
description: Use on a behavior-fix task when existing passing tests do not establish whether the reported, user-visible behavior works.
---

Translate the report into one observable expectation at the public entry point. Read just the relevant function or test rather than dumping whole files. Before editing, run the smallest existing check that exercises the expectation, or use a read-only inline example if the task prohibits editing tests. Inspect the output: an import error, missing dependency, or failure in setup is not evidence of the reported bug.

After the source change, run the same check on the same input. Compare the observed values before and after; a green unrelated suite is not a substitute. Run the relevant existing tests as a separate regression check. If the behavior cannot be exercised within the budget, state what was not verified rather than claiming success.
