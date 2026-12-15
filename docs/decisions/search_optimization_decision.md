# Search optimization decisions

## Explicit user requirements

The user requested a faster search without starting an experiment and approved eight regression cases. The pre-fix synthetic run `1039514` passed six and failed two query-count checks.

## Inherited constraints

Preserve [Explorer](../../specs/path_explorer.md) rank order, tie decisions, suffix policies and posterior state. Preserve separate construction and forward [coverage](../../specs/coverage_and_deduplication.md) and immutable historical reports.

## Retrospective decisions and evidence

- In the [Explorer](../../src/mirage/mutation/explorer.py), use equal-size permutation blocks only when the entire suffix range is unseen. Partially visited ranges still require their actual counts. This removes redundant queries without changing the chosen path.
- Reuse first-round counts and update [coverage](../../src/mirage/mutation/coverage.py) incrementally. Snapshot the results so later commits cannot change earlier reports. Keep the exhaustive implementation as a test oracle only.
- The [search regressions](../../tests/test_search.py) verify that the last rank uses 5 queries, down from 195, and the first Bandit round uses 200, down from 8,155. They compare choices and learned state against enumeration. The [full audit runs](repository_audit_decision.md#verification-and-pending-decisions) passed these checks. Query counts alone do not predict full-run throughput. No assumption about a fully traversed path space is needed.
