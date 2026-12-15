# Pilot optimization decisions

This is a retrospective record of the pre-audit implementation and measurements. Paths in the evidence column are relative to `/work/asciibase64/mirage/opt26/metrics/` on Nano4 unless stated otherwise.

## Explicit user requirements

The user requested storage and throughput improvements and a continuous ten-minute observation window without anomalies. The throughput target was 5–10× with 20× desirable. The later [capacity and iteration request](milestone_capacity_decision.md) covered formal resource planning.

## Inherited constraints

Follow [Parallel Execution](../../specs/parallel_execution.md) for separate releases, the matrix, independent items, charged attempts, sequential observations, scheduling, durable recovery and pilot acceptance. Use the [Milestone](../../specs/milestone.md) comparison rules, [recorded inputs](centaur_pilot_decision.md) and [search decisions](search_optimization_decision.md). Do not carry learned state into a formal run. Historical labels such as B08 and B13 identify measurements. The implementation lives in the grouped modules under [src/mirage](../../src/mirage/).

## Engineering decisions reconstructed from code and measurements

| Decision and affected components | Rationale and consequences | Evidence |
| --- | --- | --- |
| Skip equal-size unexplored ranges, reuse per-round coverage and retain full seed coordinates in [mutation](../../src/mirage/mutation/). | Repeated enumeration and copying dominated CPU work. Preserve rank ordering, tie decisions, updates, charged attempts, separate coverage phases and snapshot contents. Early equality checks may only reject a proven difference. Keep full resolution for complex lazy negatives to preserve signed zeros. | [Search](../../tests/test_search.py), [partial search](../../tests/test_pilot_search.py), [throughput](../../tests/test_campaign_throughput.py) and [memory](../../tests/test_campaign_memory.py) tests. Numerical comparison log `../logs/1044704.log`. |
| Use exact preimage checks and initialize fresh pinned storage gaps deterministically. Preserve existing alias bytes and input resizability. | A later absolute-offset view could read uninitialized gaps. This correctness fix changed 40 of 30,240 primary histories from B08 to B10, removing 136 cases and adding 94. B10 became the comparison point for subsequent optimizations. | `b10-branches-b08.json`, `b10-vs-b08.json`, [preimages](../../tests/test_campaign_preimages.py), [input evidence](../../tests/test_pilot_inputs.py) |
| Use one [journal](../../src/mirage/storage/journal.py) with streamed format 3 for new campaigns. Preserve the format of committed histories. | Independent compressed log streams, mirrored checkpoints and alternating pages reduce repeated writes while retaining evidence and recovery. Only proven zero padding is elided. Large eligible eight-byte buffers use separated byte planes when savings exceed 6.25%. A hard-link index coalesces verified immutable buffers only after finalization. Without hard links, physical storage increases. | [Storage and recovery](../milestone.md#campaign-journal-storage-and-recovery), `b13-check-planes.json` (3,523 distinct buffers and 9,608 references), [buffer tests](../../tests/test_campaign_buffers.py) |
| Measure startup and steady-state intervals separately. | Starting the clock only when every GPU is ready omits startup. The two windows need distinct labels and cannot replace whole-run throughput. | `summary.md`, `runs.csv`, `comparison.json` |

## Observed outcomes and limits

On 16 H200s the recorded rate changed from 122.98 cases/s in B08 to 201.70 in B10 and 240.06 in B13. Physical size changed from 558.87 GiB to 56.07 and 52.84 GiB respectively. B13 completed 416 items and 922,170 cases in 64.02 minutes. B10 and B13 agreed on coverage and CO and RO decisions for this sample. Runtime addresses and source fingerprints were considered separately. See `b13-vs-b10.json`, `b13-verify-full.json`, `b13-telemetry-600.json` and `b13-audit-600.json`.

The B13 logs show 240,562 cases in 600 seconds including startup and 252,512 in 600 seconds from GPU readiness. Telemetry and the event audit reported no anomalies in the latter window. The 1.95× B08–B13 rate increase includes the padding fix. The comparable B10–B13 increase was 1.19×. The requested throughput target remains unverified. Any new implementation requires matching preflights and the specified pilot stages before formal execution. The [repository audit](repository_audit_decision.md) used these historical measurements for provenance and ran verification tests only.
