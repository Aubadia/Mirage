# Specification alignment decisions

This retrospective log records fixes already present in the working tree at the start of the [repository audit](repository_audit_decision.md). It is based on the approved test descriptions, the diff from `16a23ab` and the current tests. It does not recreate an approval date or attribute unrecorded choices to the user.

## Explicit user requirements

The user selected the repository specifications for this work, approved the six correctness fixes and permitted exactly one correction to the existing Greedy test. The approved baseline added 22 cases across five test files.

## Inherited requirements and implementation decisions

| Decision and affected code | Rationale and consequence | Evidence |
| --- | --- | --- |
| Keep CO and skip both RO modes for `torch.as_strided_scatter` in [policy](../../src/mirage/mutation/policy.py). | An absolute storage coordinate can depend on representation. The [Milestone](../../specs/milestone.md) still requires the original Centaur observations. | [Scatter policy and offset tests](../../tests/test_milestone.py) |
| Validate actual contiguity, both channels-last flags, density and internal overlap before [coverage](../../src/mirage/mutation/coverage.py) changes. Reject premature budget exhaustion in the [Explorer](../../src/mirage/mutation/explorer.py). | Consistent but inaccurate trace metadata must not change novelty, coverage, the reserved path or learning. The Greedy fixture now uses a parameter budget of three on both sides. Its assertions are unchanged. | [Candidate atomicity, premature stop and Greedy tests](../../tests/test_search.py) |
| Preserve partial storage bytes and aliases in [wire encoding](../../src/mirage/storage/wire.py). Enforce valid NARROW ranges in [transformations](../../src/mirage/mutation/transformations.py). | A final byte can be observable through a differently typed alias. Out-of-range narrows must raise `ValueError` while legal empty endpoints remain valid. | [Nine-byte storage](../../tests/test_corpus.py) and [NARROW boundaries](../../tests/test_state_registry.py) |
| Keep measured zero separate from missing gradient timing in [analysis](../../src/mirage/analysis.py). | RQ2 cannot attribute unavailable or partially observed timing as zero cost. | [Gradient timing tests](../../tests/test_campaign.py) |

## Newly introduced assumptions and verification

The audit treats these working-tree fixes as inherited because they match the user-approved criteria. No new numerical tolerance, search budget or experimental control was introduced. The complete test runs and any remaining verification limits are recorded in the [audit log](repository_audit_decision.md#verification-and-pending-decisions).
