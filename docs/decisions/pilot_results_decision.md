# B13 pilot results and publication decisions

The user requested a GitHub checkpoint of the current results. The [repository audit](repository_audit_decision.md) established Centaur as the baseline and requires review before merging. I used a separate branch and included aggregate results so readers can evaluate the findings without transferring raw inputs or generated artifacts. The 113 files in commit `8861afa` matched the final audit SHA-256 manifest before this documentation addition. B13 predates that audit. Its measurements apply to the frozen B13 snapshot.

## Scope and evidence

The [milestone](../../specs/milestone.md) defines the comparisons. On 2026-12-15, Nano4 ran 26 APIs with 20 Centaur inputs each, search seed 42, PyTorch 2.7.1 and 2.15.0, and eight configurations per build. All 416 items completed on 16 H200 GPUs and 160 CPUs in 3,841.43 seconds. The run completed 922,170 cases at 240.06 cases/s and occupied 52.84 GiB. There were no worker restarts or timeouts. See the [optimization record](pilot_optimization_decision.md).

## Findings

- **RQ1.** In each build, Centaur observed CPU/CUDA numerical differences on two original inputs. Canonical Mirage added a third, torch.matmul index 4. Under the matched prefix of 40 device attempts per API, Centaur observed two and Mirage zero. Each Mirage prefix covered the first input and 19 mutations. The results depend on execution order.
- **RQ2.** Across both builds and all strategies, 338 of 838,212 comparable forward pairs differed. All involved CPU torch.matmul. Index 4 accounted for 218 cases also flagged by CO. Index 12 accounted for 120 RO-only cases, but CO flagged other representations of that input. Canonical Mirage alone had 32 mismatches per build, including eight RO-only. Of 913,850 requested backward comparisons, 34,479 passed and 879,371 were skipped, including 724,649 due to out= restrictions. Only four APIs contributed successful gradient comparisons.
- **RQ3.** Each search row per build issued 515,072 paths across 2,160 primaries, including 148 with zero paths. Mean new classes per primary include these zeros.

| Strategy | 2.7.1 | 2.15.0 |
| --- | ---: | ---: |
| Random | 4.6245 | 4.6245 |
| Greedy | 0.9301 | 0.9301 |
| Bandit-1 | 5.1644 | 5.1644 |
| Bandit-2 | 5.1032 | 5.1032 |
| Bandit-Full | 4.9389 | 4.9389 |
| Adaptive without coverage guidance | 5.1412 | 5.1454 |
| Mirage | 5.1537 | 5.1532 |

## Limits and follow-up

The single seed and 26 APIs limit generalization. No framework defect has been confirmed. Review numerical overflow in matmul, backward eligibility and 5,065 unexpected path terminations (5,035 overlapping writes and 30 metadata failures). These findings leave the canonical strategy unchanged. Formal results require fresh evidence for the audited source and full corpus. No publication choice is pending confirmation.

Nano4 evidence under `/work/asciibase64/mirage/opt26/` includes `metrics/b13-verify-full.json`, `metrics/runs.csv` and `b13/runs/pilot-16/items/`. Read-only aggregation jobs produced `logs/1046476-pilot-stats.log`, `logs/1046485-pilot-coverage.log` and `logs/1046496-pilot-paths.log`. Their totals reconcile to 30,240 primaries and 7,211,008 paths. The matched-prefix check read the first 20 completed CO records for each API and verified two observations per case in each arm and build.
