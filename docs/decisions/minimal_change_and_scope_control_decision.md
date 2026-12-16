# Minimal Change and Scope Control

- The user requested the supplied section verbatim in `AGENTS.md`.
- The existing “Task decisions and completion” section requires this log.
- Place the new section immediately before the related decision rules to keep existing sections intact.
- `git status --short` showed existing edits. Comparing both `cat AGENTS.md` snapshots confirmed the only change was the exact insertion. This documentation edit affects no executable entry points, so unit and E2E tests were inapplicable. No deviations or pending decisions.
