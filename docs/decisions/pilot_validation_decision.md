# Pilot validation decisions

## Explicit user requirements

The user requested fixes against the repository specifications and approved seven new regression cases for worker selection, phase deadlines, missing completion events and missing timing. The pre-fix job `1039448` had six failures and one pass.

## Inherited constraints

[Parallel Execution](../../specs/parallel_execution.md) FR-1, FR-2, FR-4, FR-6 and FR-7 require a supervisor CPU per GPU, compatible pilot workloads, phase-specific evidence and complete durable records. Preserve the unsupported items in the schedule.

## Retrospective decisions and evidence

- [Pilot selection](../../src/mirage/cluster/pilot.py) rejects an infeasible single-slot control and removes infeasible larger points from consideration. With one thread per worker, two CPUs permit one worker and three permit two. This avoids recommending an allocation the launcher must reject.
- Derive deadlines from the maximum witnessed gap for each phase across the verified stages. Check completion against submitted case identities. A fast run with incomplete evidence cannot justify a formal setting.
- [Placement](../../src/mirage/cluster/placement.py) retains B1 when calibration is unavailable. An API that both builds cannot run supplies no measured time. Preserve a missing estimate as `null` to avoid predicting zero cost.

The seven [pilot tests](../../tests/test_campaign.py) passed in the [audit runs](repository_audit_decision.md#verification-and-pending-decisions). They use synthetic timing and leave the actual worker count to the measured sweep. No user choice is pending.
