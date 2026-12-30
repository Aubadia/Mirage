# Mirage milestone on Nano4

The milestone uses [Centaur's recorded cases](https://github.com/ncsu-swat/centaur/tree/2d72c5bc7b095d456c606210f4d2156e40a0799f) and the [seven Mirage strategies](../specs/parallel_execution.md#configurations). Each API has 16 independent items across PyTorch 2.7.1 and 2.15.0. Each item processes originals and accepted mutations in order. The two Oracle ablations come from filtering the completed Mirage logs.

## What each command does

| Command | Inputs and effect |
| --- | --- |
| `init` | Creates an editable API list, `campaign.json` and `search_policy.json` in a setup directory. |
| `prepare` | Concretizes all trusted Centaur rows once and stores checksummed inputs. It makes no target calls. |
| `preflight` | **Executes compatibility fixtures** on one CPU and one allocated GPU. Run each stack separately. |
| `pilot`, `manifest` | Freeze the selected inputs, environments, settings and queues under a new name. These commands submit no jobs. `manifest --check-only` validates without publishing. |
| `run`, `resume` | **Execute work** in an allocated Slurm node task. Both use the same durable queue. |
| `status`, `pilot-report`, `analyze` | Read verified evidence without invoking targets. |
| `replay` | **Executes an explicit triage case** with saved parameters, on the original worker stack, outside campaign counts. |

Use `python -m mirage COMMAND --help` for options. The installed `mirage` entry point accepts the same arguments. Keep the setup directory, workers and all campaign roots on shared storage outside this checkout. Use a new name for any changed setting. The examples below use Bash and start at the root of this repository.

## Review locally before using the cluster

The tests use synthetic inputs, fixture bindings for Centaur and simulated Slurm resources. They do not submit jobs or read the recorded corpus. In the [development environment](../CONTRIBUTING.md), use the following checks.

```bash
uv sync --locked --dev --no-editable
uv run --no-sync mirage --help
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest tests --hypothesis-profile=ci -rs --cov=mirage
bash -n scripts/setup-workers.sh
bash -n scripts/nano4.sbatch
```

Re-sync a non-editable installation after changing source files. The project lock omits NumPy. For the portable corpus tests, add NumPy in a separate test environment. A host without an accelerator skips pinned-memory validation. Check the skip list before interpreting coverage.

| What to review | Local evidence |
| --- | --- |
| [State inspection](../specs/tensor_representation_state_model.md) and the [40 transformations](../specs/transformation_registry.md) | [State and registry tests](../tests/test_state_registry.py) exercise exact logical values, lazy bits, aliases, storage layout, forward order and branch failures. |
| [Path search](../specs/path_explorer.md) and [coverage](../specs/coverage_and_deduplication.md) | [Search tests](../tests/test_search.py) check distinct paths, proposal order, strategy learning, coverage by phase, deduplication and strategy restart. |
| [Architecture](../specs/architecture.md) and [milestone](../specs/milestone.md) | [Adapter and Oracle tests](../tests/test_milestone.py) exercise original calls, injected groups, matched VJPs, replay and a frozen synthetic worker through analysis. |
| [Parallel execution](../specs/parallel_execution.md) | [Corpus](../tests/test_corpus.py), [campaign](../tests/test_campaign.py) and [recovery](../tests/test_recovery.py) tests check portable inputs, placement, pilot decisions, RQ projections, interruption costs and journal integrity. |

Only a cluster run can establish compatibility with the installed CUDA stacks, Slurm isolation and shared filesystem. Keep the two environment records and the measured pilot report for final review.

## 1. Create the two workers

Use a clean checkout of the pinned Centaur revision. Set `INPUTS` to the directory of trusted recorded-seed files. Obtaining the corpus is a separate step. An API list alone contains no cases.

```bash
export BASE=/work/asciibase64/mirage
export CENTAUR="$BASE/centaur"
export INPUTS="$BASE/recorded/fuzz_inputs"
export W="$BASE/workers"
export SETUP="$BASE/setup"
export RUNS="$BASE/runs"
export PYTHONPATH="$PWD/src"

mkdir -p "$BASE"
git clone https://github.com/ncsu-swat/centaur.git "$CENTAUR"
git -C "$CENTAUR" checkout --detach 2d72c5bc7b095d456c606210f4d2156e40a0799f
scripts/setup-workers.sh "$CENTAUR" "$W"
export MIRAGE_LAUNCHER_PYTHON="$W/2.15.0/bin/python"
mirage_cli() {
    "$MIRAGE_LAUNCHER_PYTHON" -m mirage "$@"
}
mirage_cli init "$SETUP" --output-root "$RUNS" --apis "$CENTAUR/torch_apis.txt"
```

[Worker setup](../scripts/setup-workers.sh) creates fresh Linux x86_64 virtual environments and hashed requirements files. The older worker uses Centaur's Python 3.12 requirements. The newer worker uses Mirage's Python 3.14 and PyTorch 2.15.0 with NumPy, psutil and TensorFlow for the unmodified Centaur imports. Both load this same source tree through `PYTHONPATH`. Installing Mirage's main project into the older environment would conflict with its Python and PyTorch pins.

Use `--resolve-only` with a separate new destination to inspect dependencies first. The default package index must provide a CUDA build compatible with the site's driver. Set `MIRAGE_BACKEND_27` and `MIRAGE_BACKEND_215` to the appropriate uv PyTorch backend names if the site uses different wheel feeds. Keep the lock files and record the modules and wheel sources used. The setup script puts a copy of each hashed lock in its worker environment. The gate records the lock digest, installed package versions and local CUDA build suffixes. Both stacks use `CUBLAS_WORKSPACE_CONFIG=:4096:8` from process startup for Centaur's deterministic matrix operations.

## 2. Review the inputs and settings

Without `--apis`, `init` uses only `torch.matmul` as an example. Supply the complete included API list for the study. The CLI removes the [seven global-setting APIs](../specs/parallel_execution.md#fr-2--manifest-and-placement). Duplicate names and missing corpus files are errors. Keep unsupported APIs visible in the release where the operation is unavailable.

| Editable setting | Default and interpretation |
| --- | --- |
| `transforms`, `candidate_limit` | All 40 enum names, up to 32 distinct parameter mappings per operation. See [ordered choices](../src/mirage/mutation/transformations.py). |
| `reverse_dimensions`, `narrow_padding`, `select_extent` | Ascending dimensions, two padding elements on the first selected axis and extent two for selection. Narrow tries starts 0, 1, 2. |
| `fill`, `shifts`, `diagonal_offsets` | Zero fill, roll shifts 1 then −1, diagonal offsets 0, 1, −1. |
| `preimage_limit`, `alias_storage_limit` | 16,777,216 elements each. These bounds apply to working buffers and alias placement. |
| `alias_work_limit`, `inspection_limit` | 100,000 placement steps and 1,048,576 logical elements for bounded enumeration. Unproven alias relationships cannot qualify. |
| API policies | Review the representation-dependent and stochastic exclusions, overlap restrictions, mutation exclusions and RO allow/deny lists in the generated JSON. |
| Formal search | Seed 42, length at most 5, 256 paths per primary, 32 reverse branches per path, one CPU thread per worker. An empty tensor issues no paths. |
| Pilot | Sampling seed 0, up to 20 source rows per sampled API, initially 16 GiB per worker. Provisional heartbeat interval 5 s, heartbeat timeout 60 s, phase timeouts 600 s. |

Adjust the [policy](../src/mirage/mutation/policy.py) before the first pilot. A policy change requires a new pilot and campaign. The setup files remain editable. Each frozen campaign has its own copies, checksums and selected IDs.

## 3. Freeze the corpus and check compatibility

Use trusted files named `<api>_torch_inputs.pkl` from the pinned Centaur generator. Alternatively supply `<api>.jsonl` with `abstract`, `seed` and optional `suffix` per line. A JSONL file takes precedence for that API. Preparation preserves source order, signature variant, source seed and logical data. Use an immutable source directory. Frozen campaigns can hard-link the resulting data. Ordinary views and repeated references retain their shared storage. Preparation rejects distinct external storage handles with overlapping byte ranges when it cannot reconstruct the original sharing. Resolve the source representation before freezing those rows.

The default Linux launcher needs `bwrap`, an allocation with enforced GPU access, and permission to create isolated process and network namespaces. Workers receive a clean environment, read-only code, verified metadata, the current API's inputs, a writable item directory and disposable scratch. Replay opens the selected history read-only. Provide `--library-root /path/to/library-tree` for any additional required runtime libraries. Where the site provides its own equivalent isolation, pass `--isolation-prefix /path/to/argv.json` to preparation and both preflights. The file is a JSON array of launcher arguments preceding the Python command. The available placeholders are `{python}`, `{src}`, `{centaur}`, `{work}`, `{output}`, `{apis}`, `{inputs}`, `{campaign}` and `{item}`. Mount the required paths at their original locations. Only scratch and the active worker's item directory need write access. Keep login homes, credentials and unrelated files outside the container.

```bash
"$W/2.7.1/bin/python" -m mirage prepare --centaur-root "$CENTAUR" \
    --inputs "$INPUTS" --apis "$SETUP/apis.txt" --output "$SETUP/corpus"

# Run the following GPU commands only when ready for compatibility checks.
for v in 2.7.1 2.15.0; do
    srun --account=ACD115198 --partition=8gpus --nodes=1 --ntasks=1 \
        --cpus-per-task=8 --gpus-per-task=1 --time=04:00:00 \
        "$W/$v/bin/python" -m mirage preflight --centaur-root "$CENTAUR" \
        --apis "$SETUP/apis.txt" --output "$SETUP/environments/$v.json"
done
```

Inspect both environment files. Require a passed gate, the intended CUDA builds, identical Centaur and Mirage code and matched GPU hardware. The gate compares the native Centaur classification with the Adapter, checks input and output evidence, and tests both RO modes. It intentionally discards a live gradient graph after saving the forward pair in a temporary journal. It checks the recovered skip, the remaining sequential observations and a direct replay. Inspect `preflight.operations` for unavailable transformations. Manifest validation compares the pinned Centaur file digests, portable fixture hash and tolerance table across builds. Keep the original environment records for all pilot stages and the formal freeze. The pilot report binds their exact file checksums, including API availability and launcher settings.

Address a failed gate and use a fresh output location on the next attempt. An environment file with a failed status records the exception when the isolated process can finish writing it. A launch failure or abrupt termination may leave only the job log. Verify shared locks, sync and atomic renames across compute nodes during the separate recovery check.

## 4. Measure the pilot

Run these stages in order. Keep `PYTHONPATH`, `MIRAGE_LAUNCHER_PYTHON` and the path variables from step 1 in your submission shell. Submit from the Mirage checkout. Review `status` and the item records for each stage before using its measurements. All names below designate separate histories.

The [Slurm template](../scripts/nano4.sbatch) requests account `ACD115198`, partition `8gpus`, one node, eight host CPUs, one GPU and four hours. It sources `$HOME/.bashrc`, prints start and end times and reports elapsed seconds. For G GPUs per node, W slots per GPU and T CPU threads per worker, request at least G × (W × T + 1) CPUs on each node. Each GPU step asks Slurm for one GPU, and each worker verifies that only `cuda:0` is visible. The allocator fractions must fit together with measured non-allocator headroom.

### Functional check and sweep

```bash
CFG="$SETUP/campaign.json"
mirage_cli pilot "$CFG" --stage functional --name functional
sbatch scripts/nano4.sbatch "$RUNS/functional"
# After completion
mirage_cli status "$RUNS/functional"

# Example for 8 CPUs per GPU and enough memory for four 16 GiB workers.
CPUS=8
sweep_workers=(1 2 4)
sweeps=()
for w in "${sweep_workers[@]}"; do
    mirage_cli pilot "$CFG" --stage sweep --workers-per-gpu "$w" --name "sweep-w$w"
    sweeps+=("$RUNS/sweep-w$w")
    sbatch --cpus-per-task="$CPUS" scripts/nano4.sbatch "$RUNS/sweep-w$w"
done
```

Include every feasible point from 1, 2, 4 and 8. Adjust the example to the allocation and device capacity. Eight workers need at least nine CPUs per GPU with one thread each, and at least 128 GiB of allocator space plus headroom with the initial limits. The single-slot control is required. A timed sweep interrupted by a planned stop belongs in a separate history. Compare the recorded proposals, coverage, results, resource samples and longest gaps before accepting a common slot count.

Set `HEADROOM_GIB` from measured memory usage and the required site margin. The next commands reuse the completed roots. Review the `infeasible`, `missing_checks`, `concurrency` and `workers_per_gpu` fields of each report. A rejected point cannot win even when its measured throughput is higher.

```bash
: "${HEADROOM_GIB:?Supply the measured GPU memory margin in GiB}"
pilot_evidence() {
    mirage_cli pilot-report --functional "$RUNS/functional" --sweep "${sweeps[@]}" \
        --available-cpus "$CPUS" --headroom-gib "$HEADROOM_GIB" "$@"
}
pilot_evidence --output "$SETUP/sweep.json"
```

### One node and four nodes

```bash
mirage_cli pilot "$CFG" --stage node --name one-node --evidence "$SETUP/sweep.json"
sbatch --cpus-per-task="$CPUS" scripts/nano4.sbatch "$RUNS/one-node"
# After completion
pilot_evidence --node "$RUNS/one-node" --output "$SETUP/model.json"

mirage_cli pilot "$CFG" --stage four --name four-nodes --evidence "$SETUP/model.json"
sbatch --array=0-3 --cpus-per-task="$CPUS" scripts/nano4.sbatch "$RUNS/four-nodes"
```

The one-node report evaluates placement with leave-one-API-out fits across both builds. B2 requires identifiable fits, a shorter simulated makespan and no worse imbalance. Otherwise all queues use B1. Review held-out predictions, residuals, timing at ten originals, extrapolated APIs and the predicted four-node makespan. Missing calibration yields an unavailable time estimate. The simulated item-only duration is `estimate.makespan`. When launcher and shutdown measurements are available, `estimate.total_seconds` adds the largest measured combined startup and shutdown cost for a node once. This estimate excludes queue delays. Each phase deadline uses its own verified time gaps.

### Separate stop and recovery check

Use the same four-node settings and a new history. Arrange a Slurm time warning while an item is active. The template requests a warning 180 seconds before the limit. Use a short window suitable for your measured item lengths. The 10-minute window below is an example. After the first allocation stops, identify a host with an unfinished item from its `executions.jsonl` worker record. Exclude that host on the next submission to demonstrate cross-node resumption.

```bash
mirage_cli pilot "$CFG" --stage recovery --name recovery --evidence "$SETUP/model.json"
sbatch --array=0-3 --time=00:10:00 --cpus-per-task="$CPUS" \
    scripts/nano4.sbatch "$RUNS/recovery"
# After the planned stop
mirage_cli status "$RUNS/recovery"
: "${OLD_NODE:?Set the former host of an interrupted item}"
sbatch --array=0-3 --exclude="$OLD_NODE" --cpus-per-task="$CPUS" \
    scripts/nano4.sbatch "$RUNS/recovery"
# After recovery and the timed four-node run both finish
pilot_evidence --node "$RUNS/one-node" --four "$RUNS/four-nodes" \
    --recovery "$RUNS/recovery" --output "$SETUP/verified.json"
```

The separate recovery history must show a controlled stop, a worker on a different node for that item and equivalent observations. If no stop was witnessed, repeat this check under a fresh name with a suitable time limit. Review both environments and resolve failures, timeouts or nondeterminism before proceeding. Only a report with `accepted: true` can supply the formal settings.

## 5. Freeze and submit the full matrix

The formal manifest restores the entire included corpus. No strategy observations transfer from the pilot. The example uses four one-GPU node tasks. Choose the node count for the approved allocation and adjust the Slurm array upper bound accordingly.

```bash
NODES=4
formal=(manifest "$CFG" --formal --name milestone-01 --nodes "$NODES" \
    --evidence "$SETUP/verified.json")
mirage_cli "${formal[@]}" --check-only
mirage_cli "${formal[@]}"
ROOT="$RUNS/milestone-01"
MIRAGE_SUBMITTED_AT=$(date +%s) sbatch --array="0-$((NODES-1))" --time=48:00:00 --cpus-per-task="$CPUS" \
    scripts/nano4.sbatch "$ROOT"
mirage_cli status "$ROOT"
```

Treat 48 hours as a submission window. Resubmit the same batch command with the same root for unfinished work. Preserve the frozen files and manifest. A warning stops new claims and requests a drain to a durable boundary. Unexpected failures consume the restart allowance, defaulting to ten replacement processes per item. An interrupted target or lost graph is recorded without automatically reissuing that call.

Each node launch saves its timing in `submissions/`. When available, `SLURM_JOB_SUBMIT_TIME` and `SLURM_JOB_START_TIME` supply the queue delay in seconds. The example exports the client submission time as a fallback for the first timestamp. Refresh it for every submission. An unknown delay remains `null`. The report separates `campaign_elapsed_seconds`, which includes gaps between windows, from `active_wall_seconds`, which counts simultaneous node intervals once.

A valid `DONE` marker certifies a finalized log and summary. Read the status and the assigned node, position, weight and placement policy in `item.json`. Only `completed` denotes a completed supported item. The other terminal statuses are `unsupported`, `poisoned` and `integration_error`. Keep partial results labeled. Investigate checksum or binding errors before continuing. Never delete checkpoints to force a rerun into an existing history.

## 6. Analyze and reproduce selected observations

```bash
mirage_cli analyze "$ROOT" --output "$BASE/initial-report.json"
```

Each item keeps immutable payloads in `outputs/` and `replay/` alongside the journal. Read `items[ITEM].cases` in the report to obtain the exact JSON string in `id`. The RQ1 section reports per-API matched CO budgets and defect unions. RQ2 separates CO, forward and backward sources. The two offline configurations have no measured runtime. RQ3 search summaries and each primary's twelve coverage ratios retain their respective denominators. JSON `null` represents an unavailable ratio or measurement. Phase times can overlap. A completed worker measures checkpoint writes through durable publication before it builds its final summary. Earlier interrupted workers contribute only the time recorded before each event's own log sync. Treat checkpoint costs in interrupted histories as lower bounds. The submission clock includes finalization.

```bash
ITEM=2.15.0/mirage/torch.matmul
: "${CASE_ID:?Use the full id string of the selected recorded case}"
srun --account=ACD115198 --partition=8gpus --nodes=1 --ntasks=1 \
    --cpus-per-task=8 --gpus-per-task=1 --time=04:00:00 \
    "$MIRAGE_LAUNCHER_PYTHON" -m mirage replay "$ROOT" --item "$ITEM" \
    --case-id "$CASE_ID" --output "$BASE/triage-01.json"
```

Replay selects the recorded worker Python and verifies its build, environment, corpus, policy and journal. It reconstructs the chosen attempt with saved arguments and alias placements. It uses the recorded upstream tensors without searching or updating the original history.

Review each discrepancy for validity, reproducibility, numerical variation and integration errors. For confirmed observations, supply a JSONL file with one row per supporting source. Use the original campaign `item` and `case_id`, a stable underlying `bug` ID, a `source` of `co`, `forward` or `backward`, and Boolean fields `confirmed`, `reproduced`, `historical` and `replay_only`. Only reproduced and confirmed observations with a matching recorded anomaly contribute. Replay-only discoveries do not contribute to campaign findings.

```bash
mirage_cli analyze "$ROOT" --confirmations "$BASE/reviewed.jsonl" \
    --output "$BASE/reviewed-report.json"
```
