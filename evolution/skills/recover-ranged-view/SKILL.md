---
name: recover-ranged-view
description: Use when a line-range editor view is rejected because its range arrived as a string instead of an array.
---

Keep the original filename and line numbers. If resending the two integers as an array is not possible, use a bounded read such as `sed -n 'START,ENDp' -- 'FILE'` with the actual positive line numbers and a shell-quoted path. Check that it returned the requested excerpt. Do not drop the range and dump the whole file just to get past argument validation.
