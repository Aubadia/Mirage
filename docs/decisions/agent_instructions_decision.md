# Agent instructions

## Request

Integrate the supplied development, experiment, verification and Git policies into the repository's AGENTS.md.

## Existing conventions and decisions

- The original AGENTS.md and repository layout place approved specifications under `specs/`. Keep that path, the local Testing link, Mirage examples and Notion synchronization. Retain the supplied external research guidance for new features.
- The supplied workflow replaces separate human approval of test baselines and conflicting test changes with validation against approved specifications and documented justification for changes. Human specification approval and final review before merging still apply.
- Apply the instructions on the checked-out branch. This documentation change leaves experimental methods, artifacts and runtime entry points unchanged.

## Verification

- A Python text check verified the supplied policy blocks, unique section headings and local Markdown links. The initial check expected 13 headings. Inspection confirmed six original and six new sections, and the corrected check passed.
- Reviewed the workflow and testing changes against the attachment. The external research link was retained without checking remote access.
- Unit, E2E and experiment runs do not exercise these documentation-only changes. No executable workflow changed.

## Repository specification policy

The owner removed the Notion synchronization requirement. This supersedes
the earlier decision to maintain a second copy. The approved specifications
in `specs/` guide implementation and review. Human approval, resolution of
conflicts, and verification that the code matches the approved specifications
still apply. This change grants no approval to existing drafts.

Reviewed the specification, pre-implementation and merge instructions in
`AGENTS.md` against this decision. All three retain the repository workflow.
`git grep -i notion -- AGENTS.md` found no matches and `git diff --check`
passed for both changed documents. No executable entry point changed.
Unit tests, end-to-end tests and experiments were not run.
