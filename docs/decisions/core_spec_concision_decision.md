# Trim the five remaining Mirage specifications

- **Request.** Remove redundant wording without changing the design.
- **Baseline.** At `b88abadc`, the five specifications left untouched by
  the [previous edit](spec_concision_decision.md) total 12,587 words.
- **Editing rule.** Shorten prose around diagrams, algorithms and examples.
  Preserve definitions, constraints, failure cases and research caveats.
  Compare headings, code, diagrams, equations, tables and references with
  the baseline. No implementation or experiment changes.

## Review and validation

- `wc -w` counted 11,000 words after editing. A fresh review against
  `b88abadc` flagged two ambiguous Registry conditions. Restored explicit
  object identity for snapshot reuse and the interruption requirement
  for an unobserved phase. Previews also retain the original next-draw rule.
- The baseline comparison preserved all headings, 139 table lines, 26
  fenced blocks, 79 math expressions, 37 link targets and invariant IDs.
  All 96 local specification links resolved. The previous four drafts,
  package, tests and imported baselines remained unchanged.
- `git diff --check` and `python3 scripts/repository_checks.py staged` passed.
  The [temporary uv command](nablafuzz_baseline_spec_decision.md#verification)
  passed all 11 installation and repository tests before and after review.
  No experiments ran or artifacts changed.
