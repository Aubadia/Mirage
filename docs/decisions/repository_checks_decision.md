# Repository checks

## Request and scope

Move mechanically verifiable rules out of AGENTS.md and enforce them in the development workflow. The source is AGENTS.md at 34dcdb7, especially Spec-Anchored Development, Decision Log, Repository and Validation, and Git Commits.

## Decisions

- Use standard-library checks in tracked hooks and CI. Local hooks check the index and proposed message. CI checks committed files and the full change range so a task can span multiple commits. A changed decision file is a proxy for task documentation. Reviewers still assess relevance and completeness.
- Validate the existing specification paths linked by AGENTS.md and the naming convention. Human approval, equivalence to Notion and mapping a new component to a spec require review.
- Reject known Mirage journal names and local environment files. Retain the broader instruction because path checks cannot establish the absence of credentials or generated data.
- No changes to experiment code, data, dependencies or remote settings.

## Verification

- Initial `.venv/bin/pytest -q tests/test_repository_checks.py` failed all nine checks on missing hooks and script. The final suite passes all nine, including real Git commits with a partial index, missing logs and hook bypasses in disposable repositories.
- Independent review found uppercase Markdown extensions and files deleted later in the submitted history could evade checks. Both failures were reproduced. CI now inspects added and changed filenames throughout the range, and naming checks handle uppercase extensions.
- `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .` and `.venv/bin/pyrefly check` passed. `.venv/bin/pytest tests --hypothesis-profile=ci --cov=mirage --cov-report=term-missing -q -rs` passed 236 tests with 85% Mirage coverage. Missing NumPy caused one warning and six skips. Pinned memory requires an accelerator and accounted for one skip.
- Checked the workflow YAML locally, ran `git hook run pre-commit` with local `core.hooksPath=.githooks`, and tested `python3 scripts/repository_checks.py range origin/main HEAD` and the empty-base mode. No hosted CI run or remote branch protection change was requested.
