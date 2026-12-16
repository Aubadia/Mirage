# Experimental artifact audit

## User requirements

Add the supplied lifecycle policy to AGENTS.md. Audit the entire Mirage project and directly remove only obsolete or superseded artifacts without dependencies or remaining research value. Ask about uncertain cases. Do not create an archive.

## Inherited constraints

AGENTS.md requires minimal changes, preservation of reproducibility evidence and Slurm for heavy work. Parallel Execution FR-1 to FR-7 binds histories to their inputs, environments and implementation. Existing changes in the checkout belong to earlier work.

## Audit decisions

The unit of review is an experiment or generated artifact, including dependencies outside its own directory. Version drift alone does not authorize deletion. Check live and queued jobs separately from the last known experiment status. The original working copy of AGENTS.md had SHA-256 369613b70b150b26cf7833d9f16807dd401664f4e9a3ec1ec437d4382d6ebb06.

## Scope and dependency checks

The user confirmed that the older PoC is retired and only unreferenced material may be removed. The repository and /work are separate filesystems. Below, W denotes `/work/asciibase64/mirage` and M denotes `W/milestone-16-f2cb885`. The other, case-sensitive PoC root is `/work/asciibase64/Mirage`.

- Compared the 23 frozen run directories by their recorded Mirage source fingerprint. Six sizing runs use `c561e7cbd264`, ten earlier runs use `b50f7bac1ab9` and seven use `558b786d7ac5`. The active configuration is `M/execution/sizing/tiered.json` with `M/setup/corpus/index.json` and both sizing environments. Its ordinary report references five sizing controls. The capacity run at audit start was 1050119. Formal results do not yet exist.
- Used `squeue -a -h -o '%i %u %T %j %Z %o'`, `scontrol show job 1050119` and `sacct -X -j` for producer and audit jobs. The default queue view omitted the GPU partition. The all-partition checks immediately before removal saw only 1050119 and this audit's jobs for this user. No queued consumer was observed.
- CPU Slurm 1050832 examined 165,378 scripts, documents, configuration, checksum and report files across the checkout, both work roots and the earlier disk inventory. It checked links and recorded candidate counts. It excluded bulk payloads, installed dependencies, logs and some generated subtrees. Job 1050868 checked the two skipped large inventory files before deleting anything. Logs are in `M/logs/<job>-artifact-audit.log` or `M/logs/<job>-artifact-cleanup.log`. These are dependency checks, not byte-by-byte comparisons of every tensor.
- Checked the archived PoC source at `edf7ba8` with `git --git-dir=…/Mirage-POC.git grep`, the current paper data and build inputs, analysis scripts, runbooks, prior decisions, and frozen experiment metadata. A past inventory listing alone does not establish a live reader.

## Direct removals

Job 1050868 verified 71 exact targets and their absence after deletion. Its per-path log has SHA-256 f758a28395d05655b06bf54519e089b2018a74202078b762ca4ce5d9aab145db. No archive was created.

| Removed paths | Reason and dependency evidence |
| --- | --- |
| `W/validation/shared-1043049`, `M/metrics/filesystem-TQfDXqjQ`, `M/metrics/stage-check-1047181` | Disposable pytest and synthetic copy fixtures from completed jobs 1043049, 1046999 and 1047181. The checks allocate fresh paths, the staging test creates its own constant bytes, and only internal pytest links pointed into the fixture roots. Kept test sources and actual outcome logs. |
| `M/metrics/cache-<job>` for 1048463, 1048468, 1048986, 1049865, 1049895, 1050032 | Ruff caches from terminated checks. Validated CACHEDIR.TAG, release-specific contents and counts. New checks use their own job IDs. No subsequent build reads these paths. |
| 62 old `.coverage.<job>` files listed below | SQLite intermediates from older validation runs. The scripts set COVERAGE_FILE per job. No combine step or reader was found. Kept job reports and current coverage database `M/metrics/.coverage.1050033`. These are Python test coverage files, separate from research coverage. |
| `W/opt26/metrics/b08-usage-406.json`, `b10-usage-34.json`, `b10-usage-179.json`, `b10-usage-392.json` | Intermediate storage snapshots superseded by the corresponding 416-item reports. Job 1050880 checked consumers and both complete reports against verified item counts and manifests. The capacity reader selects by full manifest length and the analysis scripts use 416. Rechecked campaign, counts, modification order, file type and queue before unlinking. |

- `/work/asciibase64/mirage/milestone-16-f2cb885/metrics/.coverage.<job>` for 1046766, 1048464, 1048482, 1048513, 1048554, 1048579, 1048991, 1049919, 1049936.
- `/work/asciibase64/mirage/repo-audit-16a23ab/.coverage.<job>` for 1045960, 1046037, 1046053, 1046063, 1046147, 1046202, 1046223, 1046225, 1046342, 1046343.
- `/work/asciibase64/mirage/validation/.coverage.<job>` for 1041975, 1041998, 1042038, 1042052, 1042093, 1042108, 1042114, 1042172, 1042236, 1042239, 1042280, 1042294, 1042300, 1042353, 1042364, 1042371, 1042394, 1042749, 1042756, 1042762, 1042776, 1042951, 1042977, 1043020, 1043026, 1043035, 1043044, 1043073, 1043078, 1043195, 1043293, 1043295, 1043872, 1043873, 1043893, 1044080, 1044129, 1044400, 1044683, 1044697, 1044711, 1044719, 1044721.

## Retained histories

- `W/v1/runs/pilot-16` has readers in `jobs/finish.py`, `jobs/heads.py`, `jobs/prepare26.sbatch` and the historical performance report. The three `W/runs/profile-*` controls feed `jobs/diff.sbatch`, freeze checks and usage analysis. The earlier estimate of 1.52 TiB reclaimable included referenced data.
- `W/opt26/b01` through `b14` contain historical optimization controls, failed trials, source identities or setup evidence. In particular the format comparison in `docs/decisions/pilot_optimization_decision.md` and `opt26/jobs/render_report.py` uses the b08 baseline. Keep the full usage, timing, semantic comparisons, worker counts and job logs to reproduce the reports.
- Keep the frozen corpus, original Centaur attempts, failures, worker installations, setup and preflight evidence. Older M histories document resource rejections, timeouts, comparison progress, replay and sizing changes. `runs/capacity-r1` never ran, but the freeze is identified by `metrics/admission-1048954.json` and the milestone decision. Its input files are shared links. The prior node report is used by `execution/sizing/b1-preview.sbatch`. The 32.71 GiB checkpoint under `metrics/checkpoint-1048582` is explicitly opened by `execution/readback.sbatch`. Removing the payload would break that diagnostic.
- Retain the recovery source and integrity records in `W/repo-audit-16a23ab`. The existing archive is referenced in the repository audit. The final integrity and cleanup scripts also check retained builds. Paper source mappings in `technical_report/data/case-sources.json` and `current-evidence.json` reference general-state-research, joint-state-exploration, optimizer-gradient-chain, stateful-check-e2e and library-campaign. The technical report also contains api-spec-stateful-differential references. Preserve the result links to pipeline-alternating and stateful-repair. Neither the model stores nor unrelated workspaces are experiment cleanup targets.

## Retired PoC cleanup

The user ended follow-up on the old CUDA worker comparisons and authorized removal of the unreferenced parts. Job 806654 recorded five disagreements across eight trials. Job 806666 added a compiler reset and recorded none. This does not establish the cause of the earlier observations. The two cohorts were byte-identical.

- Jobs 1050847 and 1050866 reached their 15-minute limits. The second recorded directory-level results for 34 of 35 PoC roots, including both stateful-repair paths. Treated these outputs as partial. Follow-up 1050938 completed the remaining stateful-check-e2e root, searching 817,730 text files across the selected source, report and metadata formats. The targeted scan had already covered this root before deletion. Job 1050915 completed both targeted text searches across the original and linked PoC trees, scripts, technical report and current analysis inputs. Stopped overlapping scan 1050902 once the targeted checks had completed. Job 1050922 reviewed the 87 external path matches, distinguished timing decimals from job IDs, checked link counts and validated all 96 input manifest paths. References led to the newer producer and cohort. No outside reader of the retired trial payloads, progress logs or selected bytecode was found.
- The first removal attempt 1050926 exited before deletion on an unfamiliar queued job. Checked `sacct -X -n -P -o SubmitLine` for 1050927 and 1050932. They run status and pilot-report on sizing histories only. Resubmission 1050935 rechecked the queue and removed 7,599 files across 36 targets. Its log SHA-256 is `a2b3810387ce88190bed52bcdd8774ea4670c7a4f2a77a3eb0942729bc22d1a7`.
- Under `/work/asciibase64/Mirage/results/cuda-worker-scaling` removed the obsolete 806654 run and protocol, both runs' logs, the 806666 trials and summary, and the identical run-local driver copy. Kept `806666/cohort.json` (SHA-256 `50797f23a49280fc36ec658a4ff2f64704575be75960843d81b690072ebcf0a5`) and the matching producer under `protocols/a40a6419b8dc9569`. In particular, the library-campaign evidence_guided.sbatch reads this cohort. Producer and cohort hashes and existence of all 96 manifest inputs passed before and after deletion.
- Removed six PoC stdout and stderr files for runs whose original directories had already been removed per `result/archive/legacy-summaries/cleanup.json`. Historical scripts use the log directories for output. They do not read the individual retired files. Kept the directories and referenced summaries. Removed 14 generated bytecode files with matching source files present. Kept frozen snapshots and caches that have manifest references or uncertain identity. The validation command for job 780559 still points to slogdet-latest. The comparison for 775287 cites baseline 774821. Other coupled protocols, analysis reports and original replay histories remain together.

### Exact paths removed by 1050935

- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806654`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806654.err`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806654.out`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/protocols/4bbab3dce1964d54`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666.err`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666.out`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-1-1`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-2-7`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-3-10`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-4-4`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-5-4`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-6-10`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-7-7`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/trial-8-1`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/driver.py`
- `/work/asciibase64/Mirage/results/cuda-worker-scaling/806666/summary.json`
- `result/experiments/logs/mirage-parallel-761321.err`
- `result/experiments/logs/mirage-parallel-761321.out`
- `result/experiments/logs/mirage-parallel-761383.err`
- `result/experiments/logs/mirage-parallel-761383.out`
- `result/replay/logs/mirage-replay-761586.err`
- `result/replay/logs/mirage-replay-761586.out`
- `result/exploration-oracle/__pycache__/cleanup_owned.cpython-39.pyc`
- `result/exploration-oracle/__pycache__/export_metrics.cpython-39.pyc`
- `result/exploration-oracle/__pycache__/final_audit.cpython-39.pyc`
- `result/representation-pipeline/__pycache__/audit_acceptance.cpython-39.pyc`
- `result/representation-pipeline/__pycache__/final-driver.cpython-314.pyc`
- `result/parallel-pipeline/__pycache__/audit_acceptance.cpython-39.pyc`
- `result/parallel-pipeline/__pycache__/observations.cpython-39.pyc`
- `result/optimizer-gradient-chain/__pycache__/summarize_results.cpython-314.pyc`
- `result/optimizer-gradient-chain/__pycache__/summarize_results.cpython-39.pyc`
- `result/general-state-research/__pycache__/slogdet_minimal_repro.cpython-314.pyc`
- `result/general-state-research/__pycache__/slogdet_saved_evidence.cpython-314.pyc`
- `result/general-state-research/__pycache__/slogdet_saved_independent_review.cpython-314.pyc`
- `result/joint-state-exploration/__pycache__/slogdet_independent_review.cpython-39.pyc`
- `result/worker-overhead/__pycache__/support.cpython-314.pyc`

## Completion checks

- Verified the exact supplied policy once and removed it in memory to reproduce the original AGENTS.md checksum above. No other working-copy text changed in that file. Reviewed `git status --short` and `git diff --check -- AGENTS.md`. The task adds only the policy and this decision record in the checkout's source changes. No experiment code, test or configuration edits.
- Checked all 111 deletion targets with `os.path.lexists`. All were absent. The two complete 416-item storage reports, current coverage database, corpus index, control report, sizing capacity campaign and both cross-root result links remain available. Reported 10,109 regular file entries across all removals. Before deletion the counted allocated blocks totaled 287,133,696 bytes (273.83 MiB), counting shared inodes once within each fixture directory and excluding directory blocks. This is not a measured quota increase. Concurrent work also changes free space.
- The GPU capacity job 1050119 completed during the audit. No active or pending experiment was cancelled. No archive was created. No change to runtime behavior or entry points required a new unit, E2E or GPU run. Validation exercised the filesystem, recorded evidence, queue guards and the policy text. The audit covers identified Mirage project roots and local sources. It cannot establish absence of references in inaccessible external documents.
- Checked the three listings in `technical_report/data/case-sources.json`. The autocast and slogdet programs matched their recorded SHA-256 values. The add example at `technical_report/data/example-add-program.py` was already absent in the initial directory listing and in the previous repository audit source inventory. No deletion targeted technical_report. Reproducing that listing still requires its original source.

## User-authorized retirement of performance comparisons

The user subsequently confirmed direct deletion of the listed early 16-GPU run, four optimization baselines, the old comparison capacity run after successful replacement replay, the standalone unbind checkpoint and associated obsolete reports and dedicated tooling. This supersedes the earlier historical-comparison holds for these artifacts. Preserve the decision history, shared tools, reusable inputs, other experimental groups and the current sizing runs. Do not archive the retired results. Old performance and diagnostic numbers in the prior decision logs are historical observations. Raw reproduction of the deleted histories will no longer be available.

At 15:52 Taipei, two running replay jobs 1050955 and 1050956 targeted only M/runs/sizing-capacity per sacct SubmitLine. Eight new receipts were present. The current ordinary and requests reports use only sizing roots. Space before cleanup was 4,001,679,601,664 available bytes on /work. Large deletions will run through Slurm.

### Retirement checks and receipts, 2026-12-16 (Taipei)

Paths below are relative to `/work/asciibase64/mirage`, with M denoting `milestone-16-f2cb885`. Each receipt's `removed` lines give the exact deletion list. The receipts are audit evidence.

- Job 1051029 checked five campaign hashes and 416 distinct manifest entries per campaign before processing 1,824 existing item directories. The user retired the early run `v1/runs/pilot-16` and performance comparisons `opt26/{b08,b10,b11,b13}`. It first deleted `M/metrics/checkpoint-1048582`, a standalone unbind readback diagnostic. The completed 2.7.1 sizing item holds an independent output with the same content address `1319cd90be20b9056fe4dd6b968bd96760bb57ca6612f844e46ce3d2412957f9` and size of 35,121,167,140 bytes.
- Job 1051056 verified 462 supporting paths absent. These include the superseded performance report, summaries, metrics, retired job scripts, logs and checkpoint readback tools. See `M/logs/1051056-retire-reports.log` (SHA-256 `ba5a7a57085e841c44c9f4e1bff81389c38b89ceaf3f20ec2aabd82bb592c323`). The user ended the historical comparison requirement. Other optimization groups, shared tooling, test fingerprints and setup remain.
- Job 1051085 required successful completion of both Slurm replays. It checked the sizing replay bindings, eight DONE markers, ten unique required case matches with empty differences and mutation evidence in both builds before and after removal. Sizing campaign `ccfa2e303737cbd1344382e581ac3a940ddc6d40ce6e90402a14d57e636054e2` supersedes comparison campaign `7dce7fb859a3842465c465fcbee746e65895578d71fe78eaa478157f6857336f`. At 16:14:13 it verified 88 paths absent, including `M/runs/comparison-capacity`, the old requests, sweep, failed storage model, replay receipts, dedicated storage diagnostic, obsolete checksums, 16 job invocations, logs and metrics. See `M/logs/1051085-retire-capacity.log` (SHA-256 `8d57dcb710553e41d4b673fc6c7d859198c34320b21226679724fdd2c7870247`).
- Checked live and pending jobs with `squeue -a` and `sacct -X -o SubmitLine`, the sizing requests, ordinary report and tier configuration, repository references, and external batch scripts and checksums. Historical mentions and dedicated reports were retired as dependencies by user instruction. The old preview used comparison/model for job 1050130. That input and old capacity diagnostics cannot be rerun from the retired paths. Keep the shared preview script and comparison gate-code checksum for sizing, ordinary calibration, other diagnostics and node data. The frozen node input `M/runs/node/pilot.json` matched the removed sweep report byte-for-byte (SHA-256 `6c1f3ec1dd12ff38ec2fec4faab7645afe087341daf544dbdf8431ae27083933`) and remains part of that campaign.

Job 1051029 completed at 16:25:23 after 1,824 of 1,824 item deletions and removal of all five roots. See `M/logs/1051029-retire-pilots.log` (SHA-256 `e80c0f3f3b5e66a36de70d90b78f535d51053ba676bc222120ebc377617065b3`). All three cleanup jobs completed. At completion /work had 6,211,128,184,832 available bytes, a net increase of 2.0095 TiB including concurrent filesystem activity.

Final checks verified all 556 distinct receipt paths absent with `os.path.lexists`, repeated the eight-item and ten-replay checks, verified `sha256sum -c` for sizing receipts and replay bindings, and confirmed the corpus, node input and shared gate checksum survived. The sizing sweep was present and Slurm showed sizing node jobs 1051188 and 1051189. Reviewed `git status --short`, `git diff --check -- AGENTS.md` and whitespace in this untracked decision file. No archive, code, configuration or entry point changes in this follow-up. Unit, E2E and CLI selection tests were inapplicable to filesystem retirement.
