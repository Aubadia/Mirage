# Git commit policy

The user requested automatic atomic commits, the supplied English message convention and end-of-task reporting. AGENTS.md requires a decision record for each modification. Keep this record with the policy as one documentation change.

Place the supplied section before Development Workflow and normalize blank lines around the format example. Stage only that insertion against HEAD to preserve unrelated edits. No runtime, experiment or CLI behavior changes require unit or E2E tests.

Reviewed `git diff --cached` and passed `git diff --cached --check`. Python equality checks confirmed that the staged AGENTS.md contains only the requested insertion and removing it from the working copy restores the exact prior text.
