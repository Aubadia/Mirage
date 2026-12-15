# Centaur pilot input and allocation decisions

## Explicit user requirements

Use the pinned Centaur checkout to generate new recorded pilot inputs with seeds and checksums, then use 16 H200s for the initial pilot. The user approved seven tests for Boolean type preservation and Slurm step allocation. Job `1039631` initially had six failures and one pass.

## Inherited constraints

The [milestone](../../specs/milestone.md) requires unmodified Centaur behavior within each build. [Parallel Execution](../../specs/parallel_execution.md) FR-3 and FR-4 require shared ordered samples, independent installations and one GPU per step. See the [Slurm policy](slurm_execution_decision.md).

## Retrospective decisions and evidence

- Preserve seeds 43–62 and source hashes for the recorded rows. Of 36 attempted APIs, nine produced no inputs and one generation failed. Only 26 had usable data, totaling 520 originals. Keep the omissions explicit. The recorded sample is unsuitable for claiming full-corpus coverage. See `/work/asciibase64/mirage/recorded/1039580/SHA256SUMS` and `/work/asciibase64/mirage/opt26/metrics/input-audit.json`.
- Preserve Python `bool` as a dtype distinct from a Boolean value, `numpy.bool_` and `numpy.dtype(bool)` in [portable encoding](../../src/mirage/storage/wire.py). Reject unrelated classes because replay depends on matching the recorded type and input hash. [Corpus tests](../../tests/test_corpus.py) exercise round-trip, rejection and replay.
- The [scheduler](../../src/mirage/cluster/scheduler.py) requests a single GPU per step and splits a specified per-node memory limit across GPUs. Inheriting the full node request can prevent sibling steps from running. [Resource tests](../../tests/test_recovery.py) exercise independent steps with and without an explicit memory ceiling.

These checks passed during the [repository audit](repository_audit_decision.md#verification-and-pending-decisions). The [pilot optimization log](pilot_optimization_decision.md) records historical outcomes. The availability of the remaining formal inputs still requires measurement.
