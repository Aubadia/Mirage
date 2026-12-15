# Milestone capacity and iteration decisions

## Explicit user requirements

Plan for all APIs in the pinned Centaur list and every input eventually produced. Estimate the capacity limit while inputs remain unavailable. Improve storage and throughput towards a one-to-three-day run. Prefer short development iterations.

## Inherited constraints

Use the [recorded pilot inputs](centaur_pilot_decision.md), [historical measurements](pilot_optimization_decision.md), [pilot admission rules](pilot_validation_decision.md) and [formal matrix](../../specs/parallel_execution.md#configurations). The formal run keeps every included row across 12,544 items for 784 APIs. The 256-path budget is an upper bound. Use measured work for planning.

## Retrospective assumptions, decisions and evidence

- Test [exact equality](../../src/mirage/mutation/state.py) and [lossless storage](../../src/mirage/storage/) on fixed paths and buffers during iteration. An earlier 45-path comparison retained all 691 attempts and 231 candidates after accounting for runtime addresses. A 12-buffer comparison saved 12.3% of bytes with higher encoding and decoding time. Scope these results to those samples. The Nano4 logs are `/work/asciibase64/mirage/opt26/logs/1045505.log` and `1045745.log`.
- Historical estimates used the 520 measured inputs and sampled API profiles for the 758 unmeasured APIs. Each simulated API shared the same reference across all configurations. Reserve space for in-progress duplicates before hard-linking completed outputs. Include the measured long tail and launcher overhead in the estimate. B1 was retained because B2 failed to shorten the held-out makespan.
- At 20 inputs per unmeasured API, the resulting 15,680-input scenario had median estimates of 42.97 hours and 1.75 TiB on eight H200s with 80 CPUs, or 21.70 hours and 1.73 TiB on sixteen with 160 CPUs. Those estimates used different measured revisions, B11 and B13. They exclude queueing, input generation and new acceptance checks. The then-current disk allowance was 4.27 TiB. With that allowance the median joint 72-hour and storage limits were 26,273 and 38,709 originals respectively.

The input count, cost distribution and available storage remain unresolved for a full run. Recalculate with the complete corpus before committing resources. The estimates cannot be used to drop rows or select an unverified worker count. See `/work/asciibase64/mirage/opt26/metrics/summary.md`, `limits.csv`, `scenarios.csv` and `runs.csv`. No formal campaign was started by the [repository audit](repository_audit_decision.md).
