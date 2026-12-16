# Test review policy

The user approved three edits to AGENTS.md removing mandatory human approval for test baselines and corrections to conflicting tests. Agents must validate and freeze the baseline against approved specifications and justify corrections. Keep test-first development, specification approval, independent review and human review before merge.

The Git Commit Policy requires an isolated commit. A temporary index excludes unrelated changes. Python confirmed exactly three changed lines in both the working copy and staged text. All remaining lines matched their respective originals. Staged diff review and `git diff --cached --check` passed. This documentation change affects no runtime or CLI behavior, so unit and E2E runs are inapplicable.
