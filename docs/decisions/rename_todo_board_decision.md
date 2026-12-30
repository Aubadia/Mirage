# Rename the Mirage to-do board

The user requested renaming untitled.todos to mirage.todos. AGENTS.md requires a commit. Because the original board was untracked, Git records the renamed board as a new file.

The old path is absent and git hash-object returned the same hash before and after the move. Both files measured zero bytes. git grep found no tracked references to update. The staged change covers only the board and this log. No Python entry points changed, so unit and E2E tests were skipped.
