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

Use `python -m mirage COMMAND --help` for options. The installed `mirage` entry point accepts the same arguments. Spell out long option names. Keep the setup directory, workers and all campaign roots on shared storage outside this checkout. Use a new name for any changed setting. The examples below use Bash and start at the root of this repository.

The [campaign matrix](../src/mirage/cluster/campaign.py) runs the unmutated `centaur` baseline, adaptive `mirage`, `mirage-random`, `mirage-greedy`, `mirage-bandit-1`, `mirage-bandit-2`, `mirage-bandit-full` and `mirage-wo-coverage`. Only [analysis](../src/mirage/analysis.py) computes `mirage-wo-co` and `mirage-wo-ro` from the `mirage` history. Names of historical performance measurements never select code.

## Review locally before using the cluster

The tests use synthetic inputs, fixture bindings for Centaur and simulated Slurm resources. They do not submit jobs or read the recorded corpus. In the [development environment](../CONTRIBUTING.md), run these checks locally. On Slurm submit them with [the batch template](../AGENTS.md#local-and-slurm-execution).

```bash
uv sync --locked --dev --no-editable --reinstall-package mirage
uv run --no-sync mirage --help
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest tests --hypothesis-profile=ci -rs --cov=mirage
bash -n scripts/setup-workers.sh
bash -n scripts/nano4.sbatch
```

Re-sync a non-editable installation after changing source files. The project and newer worker share the PyTorch and NumPy pins in [pyproject.toml](../pyproject.toml) for portable inputs and strided storage. The older worker keeps Centaur's own requirements. A host without an accelerator skips pinned-memory validation. Check the skip list before interpreting coverage.

| What to review | Local evidence |
| --- | --- |
| [State inspection](../specs/tensor_representation_state_model.md) and the [40 transformations](../specs/transformation_registry.md) | [State and registry tests](../tests/test_state_registry.py) exercise exact logical values, lazy bits, aliases, storage layout, forward order and branch failures. |
| [Path search](../specs/path_explorer.md) and [coverage](../specs/coverage_and_deduplication.md) | [Search tests](../tests/test_search.py) check distinct paths, proposal order, strategy learning, coverage by phase, deduplication and strategy restart. |
| [Architecture](../specs/architecture.md) and [milestone](../specs/milestone.md) | [Adapter and Oracle tests](../tests/test_milestone.py) exercise original calls, injected groups, matched VJPs, replay and a frozen synthetic worker through analysis. |
| [Parallel execution](../specs/parallel_execution.md) | [Corpus](../tests/test_corpus.py), [campaign](../tests/test_campaign.py) and [recovery](../tests/test_recovery.py) tests check portable inputs, placement, pilot decisions, RQ projections, interruption costs and journal integrity. |
| [Same-node assistance](../specs/parallel_execution.md#large-input-scheduling-and-admission) | Check [dispatch and GPU reuse](../tests/test_large_assistance.py), [source and pressure evidence](../tests/test_assistance_evidence.py), [resource failures and admission](../tests/test_assistance_admission.py) and [measured deadlines](../tests/test_assistance_deadlines.py). |

Only a cluster run can establish compatibility with the installed CUDA stacks, Slurm isolation and shared filesystem. Keep the two environment records and the measured pilot report for final review.

## 1. Create the two workers

Use a clean checkout of the [pinned Centaur revision](../src/mirage/centaur/REVISION). Set `INPUTS` to the directory of trusted recorded-seed files. Obtaining the corpus is a separate step. An API list alone contains no cases.

```bash
export BASE="/work/$USER/mirage"
export CENTAUR="$BASE/centaur"
export INPUTS="$BASE/recorded/fuzz_inputs"
export W="$BASE/workers"
export SETUP="$BASE/setup"
export RUNS="$BASE/runs"

mkdir -p "$BASE/logs"
git clone https://github.com/ncsu-swat/centaur.git "$CENTAUR"
git -C "$CENTAUR" checkout --detach "$(cat src/mirage/centaur/REVISION)"
sbatch --wait --account=ACD115198 --partition=8gpus --nodes=1 \
    --cpus-per-task=8 --gpus-per-node=0 --time=04:00:00 \
    --output="$BASE/logs/setup-%j.log" scripts/setup-workers.sh "$CENTAUR" "$W"
export MIRAGE_LAUNCHER_PYTHON="$W/2.15.0/bin/python"
mirage_cli() {
    local gpus=0
    case "$1" in
        preflight|replay) gpus=1 ;;
    esac
    sbatch --wait --partition=h200_256gpu --mem="${CLI_RAM:-96G}" --gpus-per-node="$gpus" --output="$BASE/logs/$1-%j.log" \
        scripts/nano4.sbatch --cli "$@"
}
mirage_cli init "$SETUP" --output-root "$RUNS" --apis "$CENTAUR/torch_apis.txt"
```

[Worker setup](../scripts/setup-workers.sh) creates fresh Linux x86_64 virtual environments and hashed requirements files. It passes the interpreter found by `uv python find` to `uv venv`. If no local interpreter is found it requests a managed interpreter of the same Python version. The older worker uses Centaur's Python 3.12 requirements. The newer worker uses Mirage's Python 3.14 and PyTorch 2.15.0 with NumPy, psutil and TensorFlow for the unmodified Centaur imports. Both load this same source tree through `PYTHONPATH`. Installing Mirage's main project into the older environment would conflict with its Python and PyTorch pins.

Run `mirage_cli` from the submission shell. It submits each auxiliary command as a batch job and waits for completion. Read stdout and errors in `$BASE/logs/<command>-<job-id>.log`. Check the job exit status before continuing. Submit a frozen queue as the sole absolute argument to `scripts/nano4.sbatch`.

The launcher uses the checkout's `.venv/bin/python` only when `MIRAGE_LAUNCHER_PYTHON` is unset. It resolves relative interpreter paths from the submission checkout and rejects an empty or non-executable path. The launcher selects that checkout's `src/` and excludes the current directory from Python's module search. Its internal GPU steps inherit the controller's package location. Submit every step from the same clean source tree.

Use `--resolve-only` with a separate new destination to inspect dependencies first. The default package index must provide a CUDA build compatible with the site's driver. Set `MIRAGE_BACKEND_27` and `MIRAGE_BACKEND_215` to the appropriate uv PyTorch backend names if the site uses different wheel feeds. Keep the lock files and record the modules and wheel sources used. The setup script puts a copy of each hashed lock in its worker environment. The gate records the lock digest, installed package versions and local CUDA build suffixes. Both stacks use `CUBLAS_WORKSPACE_CONFIG=:4096:8` from process startup for Centaur's deterministic matrix operations.

## 2. Review the inputs and settings

Without `--apis`, `init` uses only `torch.matmul` as an example. Without `--output-root`, it writes the absolute path to `$SETUP/runs` in the template. Supply the complete included API list for the study. Preparation and the default campaign exclude the [seven global-setting APIs](../specs/parallel_execution.md#fr-2--manifest-and-placement). Duplicate names and missing corpus files are errors. Keep unsupported APIs visible in the release where the operation is unavailable.

| Editable setting | Default and interpretation |
| --- | --- |
| `transforms`, `candidate_limit` | All 40 enum names, up to 32 distinct parameter mappings per operation. See [ordered choices](../src/mirage/mutation/transformations.py). |
| `reverse_dimensions`, `narrow_padding`, `select_extent` | Ascending dimensions, two padding elements on the first selected axis and extent two for selection. Narrow tries starts 0, 1, 2. |
| `fill`, `shifts`, `diagonal_offsets` | Zero fill, roll shifts 1 then −1, diagonal offsets 0, 1, −1. |
| `preimage_limit`, `alias_storage_limit` | 16,777,216 elements each. These bounds apply to working buffers and alias placement. |
| `alias_work_limit`, `inspection_limit` | 100,000 placement steps and 1,048,576 logical elements for bounded enumeration. Unproven alias relationships cannot qualify. |
| API policies | Review the representation-dependent and stochastic exclusions, overlap restrictions, mutation exclusions and RO allow/deny lists in the generated JSON. |
| Formal search | Seed 42, length at most 5, 256 paths per primary, 32 reverse branches per path, one CPU thread per worker. An empty tensor issues no paths. |
| Pilot | The generic template allows 20 per API. The 16-H200 pilot uses seed 0 and at most two originals for each comparable sample, 16 GiB per ordinary worker and a 134 GiB single-worker capacity trial. Provisional heartbeat interval 5 s, heartbeat timeout 60 s, phase timeouts 600 s. |

Adjust the [policy](../src/mirage/mutation/policy.py) before the first pilot. A policy change requires a new pilot and campaign. The setup files remain editable. Only editable settings can inherit defaults. Each frozen campaign has its own complete resolved policy, checksums and selected IDs. The reader verifies the schema, file references, stage, settings, policy and ordered source indices and IDs. Queue validation checks complete matrix membership, node indices, weights and positions before dispatch. Historical records remain inspectable with a compatible reader. Dispatch verifies the current Mirage sources against preflight before claiming work. A changed implementation requires new preflights and pilot evidence.

`pilot` defaults to the one-node stage. It fixes the stage allocation, applies measured settings from `--evidence`, then applies explicit command options subject to validation. A sweep establishes the worker count and timeouts. The one-node report also supplies GPUs per node. `manifest` preserves the input configuration's pilot flag and cap unless `--formal` is supplied. Use `--formal` with accepted evidence to restore every input and validate the formal settings.

## 3. Freeze the corpus and check compatibility

Use trusted files named `<api>_torch_inputs.pkl` from the pinned Centaur generator. Alternatively supply `<api>.jsonl` with `abstract`, `seed` and optional `suffix` per line. A JSONL file takes precedence for that API. Preparation preserves source order, signature variant, source seed and logical data. Use an immutable source directory. Frozen campaigns can hard-link the resulting data. Ordinary views and repeated references retain their shared storage. Preparation rejects distinct external storage handles with overlapping byte ranges when it cannot reconstruct the original sharing. Resolve the source representation before freezing those rows.

The CLI uses `prepare --inputs` or the checkout's `.tmp/fuzz_inputs` directory. For direct [Adapter](../src/mirage/centaur/adapter.py) use without an explicit case stream, `MIRAGE_CORPUS` selects a frozen index. When unset, `MIRAGE_CENTAUR_INPUTS` selects recorded files and otherwise defaults to `.tmp/fuzz_inputs` under `MIRAGE_CENTAUR_ROOT`. An explicitly empty input selector is invalid. Campaign workers always receive the ordered frozen case stream. Workers and replay use the Centaur checkout from the verified environment record.

The default Linux launcher needs `bwrap`, an allocation with enforced GPU access, and permission to create isolated process and network namespaces. Workers receive a clean environment, read-only code, verified metadata, the current API's inputs, a writable item directory and disposable scratch. Replay opens the selected history read-only. Provide `--library-root /path/to/library-tree` for any additional required runtime libraries. Where the site provides its own equivalent isolation, pass `--isolation-prefix /path/to/argv.json` to preparation and both preflights. The file is a JSON array of launcher arguments preceding the Python command. The available placeholders are `{python}`, `{src}`, `{centaur}`, `{work}`, `{output}`, `{apis}`, `{inputs}`, `{campaign}` and `{item}`. Mount the required paths at their original locations. Only scratch and the active worker's item directory need write access. Keep login homes, credentials and unrelated files outside the container.

```bash
# Set these once for all preflights and preparation. On the measured Nano4 setup use runtime_args=(--library-root "$BASE/python").
runtime_args=()
CLI_RAM=960G MIRAGE_LAUNCHER_PYTHON="$W/2.7.1/bin/python" mirage_cli prepare --centaur-root "$CENTAUR" \
    "${runtime_args[@]}" --inputs "$INPUTS" --apis "$SETUP/apis.txt" --output "$SETUP/corpus"

# Run the following GPU commands only when ready for compatibility checks.
for v in 2.7.1 2.15.0; do
    MIRAGE_LAUNCHER_PYTHON="$W/$v/bin/python" mirage_cli preflight --centaur-root "$CENTAUR" \
        "${runtime_args[@]}" --apis "$SETUP/apis.txt" --output "$SETUP/environments/$v.json"
done
```

Inspect both environment files. Require a passed gate, the intended CUDA builds, identical Centaur and Mirage code and matched GPU hardware. A pinned pilot requires an explicit Boolean availability result for each included API in both builds. A value of `false` keeps that build's items in the manifest as unsupported. The gate compares the native Centaur classification with the Adapter, checks input and output evidence, and tests both RO modes. It intentionally discards a live gradient graph after saving the forward pair in a temporary journal. It checks the recovered skip, the remaining sequential observations and a direct replay. Inspect `preflight.operations` for unavailable transformations. Manifest validation compares the pinned Centaur file digests, portable fixture hash and tolerance table across builds. Keep the original environment records for all pilot stages and the formal freeze. The pilot report binds their exact file checksums, including API availability and launcher settings.

Address a failed gate and use a fresh output location on the next attempt. An environment file with a failed status records the exception when the isolated process can finish writing it. A launch failure or abrupt termination may leave only the job log. Verify shared locks, sync and atomic renames across compute nodes during the separate recovery check.

## 4. Measure the 16-H200 pilot

**Continuing the approved run.** Keep the sealed functional, sweep, capacity, replay, one-node and storage results. Restore the original paths and the `pilot_evidence` function below, then go to [assistance qualification](#qualify-same-node-assistance). If pressure already finished, retain its source archive and skip its execution too. The bridge checks for the reviewed scheduler change. Passing the same source directory twice or rebuilding the old controls with the new checkout cannot establish that change. The [decision log](decisions/large_item_assistance_decision.md) identifies each source and result.

Use the [approved tier plan](../specs/parallel_execution.md#large-input-scheduling-and-admission) for this milestone. A setup without `tiers` selects the earlier single-policy protocol. It cannot use the new evidence. Require matching source digests and fresh preflights for both builds. Record physical free bytes on the run filesystem immediately after the full corpus is published. Reuse that measurement for the entire campaign.

Use partition `h200_256gpu` and allocate enough host memory for each Slurm operation. Submit Python setup work inside a CPU batch script from the repository root using the [batch template](../AGENTS.md#local-and-slurm-execution). Set `PYTHONPATH="$PWD/src"`. Pass the measured free byte count as `FREE_AFTER_FREEZE`. The two headroom values below come from measurement 1048094. Re-establish them after a hardware or worker change.

```python
import json
import os
from dataclasses import asdict
from pathlib import Path
from mirage.cluster.resources import TierPlan

setup = Path(os.environ["SETUP"])
table = json.loads((setup / "corpus/index.json").read_bytes())["apis"]
plan = TierPlan.build(
    table,
    free_bytes_after_freeze=int(os.environ["FREE_AFTER_FREEZE"]),
    ordinary_headroom_gib=8,
    large_headroom_gib=2,
)
options = json.loads((setup / "campaign.json").read_bytes())
options.update(
    tiers=asdict(plan),
    nodes=4,
    gpus_per_node=4,
    workers_per_gpu=1,
    pilot=True,
    sampling_seed=0,
    max_cases_per_api=2,
    gpu_memory_gib=16,
)
with (setup / "tiered.json").open("x") as out:
    json.dump(options, out)
print(plan.fingerprint(), plan.capacity_indices())
```

Any input with at least 1 GiB of logical tensor bytes promotes the entire API. Every release and configuration keeps that tier, including the rows omitted from the pilot. The capacity diagnostic exercises the two highest API maxima, the closest maximum above or at the threshold and an eligible small mutation witness in the large tier. CPU and CUDA inputs, completed calls, applicable RO observations and exact replays are required in both builds.

### Controls and capacity

The functional check and each feasible sweep use the same eight ordinary APIs in independent histories. Capacity uses a separate single-device history with one worker at 134 GiB. The five ordinary controls may run concurrently with distinct allocations. Keep timings separate. Run `status` through `mirage_cli` on completed histories before using them.

```bash
CFG="$SETUP/tiered.json"
CPUS=10
HEADROOM_GIB=8
card=(--partition=h200_256gpu --nodes=1 --gpus-per-node=1 --cpus-per-task="$CPUS")
mixed=(--partition=h200_256gpu --nodes=1 --gpus-per-node=4 --cpus-per-task=40 --mem=1600G)
mirage_cli pilot "$CFG" --stage capacity --name capacity
sbatch "${card[@]}" --mem=1120G --time=12:00:00 scripts/nano4.sbatch "$RUNS/capacity"
mirage_cli pilot "$CFG" --stage functional --name functional
sbatch "${card[@]}" --mem=160G scripts/nano4.sbatch "$RUNS/functional"
sweeps=()
for w in 1 2 4 8; do
    mirage_cli pilot "$CFG" --stage sweep --workers-per-gpu "$w" --name "sweep-w$w"
    sweeps+=("$RUNS/sweep-w$w")
    sbatch "${card[@]}" --mem=160G scripts/nano4.sbatch "$RUNS/sweep-w$w"
done
```

Select the highest throughput among safe, comparable points. A tie uses fewer workers. W=8 is the target. If it does not win, report the measurements for review. All points must fit the measured allocator and non-allocator limits plus one CPU for the supervisor. Do not change W or a tier after freeze.

### Replay and measured settings

After completion, request the precise replay coordinates. The first report remains unaccepted. Use only the entries in `capacity.required_replays`. Each contains the exact item and case ID. Submit the following replay command once for each entry with its own new JSON output path in `RECEIPTS`. Use sufficient CPU RAM for verification and replay. Replay uses the item's pinned build, the same GPU quota and a read-only journal.

```bash
RECEIPTS="$SETUP/capacity-replays"
mkdir "$RECEIPTS"
pilot_evidence() {
    mirage_cli pilot-report --functional "$RUNS/functional" --sweep "${sweeps[@]}" \
        --capacity "$RUNS/capacity" --available-cpus "$CPUS" --headroom-gib "$HEADROOM_GIB" "$@"
}
pilot_evidence --output "$SETUP/requests.json"
# Repeat for each recorded ITEM, CASE_ID and unique RECEIPT name.
sbatch "${card[@]}" --mem=1120G --time=12:00:00 scripts/nano4.sbatch --cli \
    replay "$RUNS/capacity" --item "$ITEM" --case-id "$CASE_ID" --output "$RECEIPTS/$RECEIPT.json"
# After every replay has completed
pilot_evidence --capacity-replays "$RECEIPTS" --output "$SETUP/sweep.json"
```

The receipt directory must have exactly one matched result per requested case and no unrelated JSON files. A bare device allocation, a missing replay, a comparison against a different campaign or a resource error blocks the mixed stages. Capacity data stay outside RQ analysis. Use `pilot-report` for capacity and `analyze` only for full research matrices.

### Mixed placement and recovery

Each mixed stage uses the same 32-API stratified sample and original IDs, with any supplemental tier recorded separately. Each node reserves 1,024 GiB for the designated GPU, 160 GiB for each other GPU and 96 GiB for the controller and overhead. The designated GPU checks memory again before opening ordinary slots when the large queue empties. The one-node reference runs without assistance. A low filesystem reserve stops new claims.

```bash
mirage_cli pilot "$CFG" --stage node --name one-node --evidence "$SETUP/sweep.json"
sbatch "${mixed[@]}" scripts/nano4.sbatch "$RUNS/one-node"
# After the one-node validation
pilot_evidence --capacity-replays "$RECEIPTS" --node "$RUNS/one-node" --output "$SETUP/model.json"
MODEL="$SETUP/model.json"
storage_args=()
```

Inspect `storage.fits` and the per-item values in `storage.measurements.ordinary.writers`. When the projection fits, proceed to assistance qualification below. A failed projection blocks formal execution. If one ordinary API's extrapolated peak causes the shortfall, the approved full-input storage diagnostic can measure that API separately. Use the following commands **only for that failed model**. The API comes from the model. The diagnostic uses the measured concurrency on one GPU and runs both builds and all eight configurations over the API's entire corpus.

```bash
mirage_cli pilot "$CFG" --stage storage --name storage --evidence "$MODEL"
sbatch "${card[@]}" --mem=160G --time=12:00:00 scripts/nano4.sbatch "$RUNS/storage"
# After all sixteen items complete
mirage_cli status "$RUNS/storage"
storage_args=(--storage "$RUNS/storage")
MODEL="$SETUP/measured-space.json"
pilot_evidence --capacity-replays "$RECEIPTS" --node "$RUNS/one-node" \
    "${storage_args[@]}" --output "$MODEL"
```

Keep the failed report and its independent diagnostic. Review `storage.supplement` for the initial projection, campaign identities, ordered source IDs, job windows, completion digests and allocated bytes. A file shared between completed items counts in full toward each writer's pre-sharing size. The revised peak includes every other API's projection and every measured sample floor. The retained-data estimate and reserve remain in effect. Keep passing the same `--storage` path to subsequent reports. The formal freeze reopens this history. The diagnostic contributes no placement, timing calibration, training state or research counts.

### Qualify same-node assistance

For the [reviewed change of scheduler](decisions/large_item_assistance_decision.md) retain the completed controls, replays, one-node history and storage diagnostic with their original preflights. Set `REFERENCE_SOURCES` to the extracted `src/mirage` directory of their verified source archive. Finish dependent work with the original checkout. Use the reviewed new checkout for the following steps. The new preflights must match the original workers, settings, Centaur revision, dependencies and compatibility results. Keep the same library and isolation flags in `runtime_args`.

```bash
: "${REFERENCE_SOURCES:?Set the verified original Mirage package directory}"
test -f "$REFERENCE_SOURCES/cluster/scheduler.py"
mkdir -p "$SETUP/assistance/environments"
for v in 2.7.1 2.15.0; do
    MIRAGE_LAUNCHER_PYTHON="$W/$v/bin/python" mirage_cli preflight --centaur-root "$CENTAUR" \
        "${runtime_args[@]}" --apis "$SETUP/apis.txt" --output "$SETUP/assistance/environments/$v.json"
done
```

Copy the tiered JSON to `$SETUP/assistance/tiered.json`. Change only `environments` to reference the two new absolute paths. Preserve the original corpus, API list, policy and output paths using absolute paths. Compare both source inventories. A missing proof or a change in research sources blocks this transition. The diagnostic may overlap independent work on the original checkout. Wait for each freeze and execution to finish before reading its results.

```bash
CFG="$SETUP/assistance/tiered.json"
mirage_cli pilot "$CFG" --stage pressure --name pressure --workers-per-gpu 8
sbatch "${mixed[@]}" scripts/nano4.sbatch "$RUNS/pressure"
# After pressure, the original one-node run and any necessary storage diagnostic finish
mirage_cli status "$RUNS/pressure"
assistance_args=(--pressure "$RUNS/pressure" --reference-sources "$REFERENCE_SOURCES")
```

If the reporting code changed after pressure, keep the verified pressure package and both preflights. Repeat the two preflights in a fresh directory using the reviewed reporting checkout. Point a new tiered JSON at those records. Set `PRESSURE_SOURCES` to the verified pressure archive's extracted `src/mirage` directory and `REPORTING_CONFIG` to the new JSON path. Only the reviewed reporting changes in `cli.py`, `cluster/pilot.py` and `cluster/assistance.py` qualify. Check their diffs and all three source inventories before proceeding. Keep the existing arguments for unchanged sources.

```bash
if [[ -n ${PRESSURE_SOURCES:-} || -n ${REPORTING_CONFIG:-} ]]; then
    CFG="${REPORTING_CONFIG:?Set the configuration with the new preflights}"
    assistance_args+=(--pressure-sources "${PRESSURE_SOURCES:?Set the pressure package directory}" --current-config "$CFG")
fi
MODEL="$(dirname "$CFG")/qualified.json"
pilot_evidence --capacity-replays "$RECEIPTS" --node "$RUNS/one-node" \
    "${storage_args[@]}" "${assistance_args[@]}" --output "$MODEL"
```

Pressure uses the maximum original of each candidate in both builds under Centaur CO, plus small ordinary cases for the handoff. Verified heartbeat and phase gaps contribute to the corresponding tier’s timeout limits. Pressure contributes no research counts, placement timings or worker selection data. Check `assistance.eligible`, `assistance.pressure`, the new environment hashes and the space for eight concurrent large writers. A candidate needs both device calls, checkpoint writes and at most 384 GiB worker PSS per build. Require actual overlap involving both builds and a qualified API in the mixed sample. Other APIs stay on the designated step.

The controller waits for all three ordinary steps to exit successfully and verifies completed items and released leases. It may then request one replacement step with 480 GiB on a released GPU. Both large steps use W=1 and 134 GiB per worker. The designated step keeps 1,024 GiB and the node retains 96 GiB for overhead. The assistant can take only an eligible, unopened head of the same node queue. Large resumptions stay on the designated step. Verify `submissions[].assistance` against the actual times, assignments, physical UUIDs and Slurm step allocations. Count reused devices once per time interval.

### Four-node repeat and controlled stop

Use the qualified model above with the verified storage measurements when a diagnostic was required. Require the assistance proof and a passing storage check. Check that only the four-node repeat and recovery remain.

```bash
mirage_cli pilot "$CFG" --stage four --name four-nodes --evidence "$MODEL"
sbatch "${mixed[@]}" --array=0-3 scripts/nano4.sbatch "$RUNS/four-nodes"
# Independent, untimed recovery. Set STOP_WINDOW from the observed overlap of both tiers.
mirage_cli pilot "$CFG" --stage recovery --name recovery --evidence "$MODEL"
sbatch "${mixed[@]}" --array=0-3 --time="$STOP_WINDOW" scripts/nano4.sbatch "$RUNS/recovery"
# Require all previous owners to have exited. Exclude former hosts of both witnesses.
sbatch "${mixed[@]}" --array=0-3 --exclude="$OLD_NODES" scripts/nano4.sbatch "$RUNS/recovery"
# After both histories complete
pilot_evidence --capacity-replays "$RECEIPTS" --node "$RUNS/one-node" "${storage_args[@]}" \
    "${assistance_args[@]}" --four "$RUNS/four-nodes" --recovery "$RUNS/recovery" --output "$SETUP/verified.json"
```

Require observed assistance in each completed history and the same research signature as the original one-node run. Keep the new configuration and verified report together for formal preparation and resumption. The Slurm warning is requested 180 seconds before expiry. Recovery requires a recorded stop of an unfinished item in each tier and matching results after resumption on other physical hosts. Review all per-tier observed and censored gaps, job windows, physical UUIDs and handoffs. Independent leave-one-API-out fits must both be identifiable for B2 and jointly improve makespan without worsening imbalance. Otherwise the entire campaign uses B1. Missing calibration leaves the ETA unavailable. Zero-weight item startup is reported separately.

Review `storage.measurements`, projected retained data, simultaneous copies, free space and the 10% reserve. The estimate uses measured filesystem blocks and counts verified hard links once. Host memory, disk and run time remain subject to unsampled outputs. Only an accepted report with no missing checks and sufficient current free space admits formal execution.

## 5. Freeze and submit the full matrix

The formal manifest restores the entire included corpus. No strategy observations transfer from the pilot. Use the four logical nodes, four physical H200 devices per node and the same tier policy verified in step 4.

```bash
NODES=4
formal=(manifest "$CFG" --formal --name milestone-01 --nodes "$NODES" \
    --evidence "$SETUP/verified.json")
mirage_cli "${formal[@]}" --check-only
```

Stop here for a readiness review. Check the item count, resource estimates and remaining space. The following commands publish a new formal campaign and start GPU work only after launch approval.

```bash
mirage_cli "${formal[@]}"
ROOT="$RUNS/milestone-01"
MIRAGE_SUBMITTED_AT=$(date +%s) sbatch "${mixed[@]}" --array="0-$((NODES-1))" --time=48:00:00 \
    scripts/nano4.sbatch "$ROOT"
mirage_cli status "$ROOT"
```

Treat 48 hours as a submission window. Resubmit the same batch command with the same root for unfinished work. Preserve the frozen files and manifest. A warning stops new claims and requests a drain to a durable boundary. Unexpected failures consume the restart allowance, defaulting to ten replacement processes per item. An interrupted target or lost graph is recorded without automatically reissuing that call.

Each node launch saves its timing in `submissions/`. When available, `SLURM_JOB_SUBMIT_TIME` and `SLURM_JOB_START_TIME` supply the queue delay in seconds. The example exports the client submission time as a fallback for the first timestamp. Refresh it for every submission. An unknown delay remains `null`. The report separates `campaign_elapsed_seconds`, which includes gaps between windows, from `active_wall_seconds`, which counts simultaneous node intervals once.

A valid `DONE` marker certifies a finalized log and summary. Read the status and the assigned node, position, weight and placement policy in `item.json`. Only `completed` denotes a completed supported item. The other terminal statuses are `unsupported`, `poisoned` and `integration_error`. Keep partial results labeled. Investigate checksum or binding errors before continuing. Never delete checkpoints to force a rerun into an existing history.

### Campaign journal storage and recovery

New pilot and formal items use format 3. Each line of the three append-only JSONL logs holds a dictionary reset flag, one flushed DEFLATE fragment in base64 and optional buffer definitions. Each log has an independent compression dictionary. It resets on writer handoff and at bounded block boundaries. An oversized event occupies a block of its own. The reader can recover any committed prefix without a later line. All attempts, including failures and duplicate candidates, remain available for replay and analysis.

Within an item, byte-identical buffers share a SHA-256 reference. A writer may retain one immutable buffer between 1 and 96 MiB. It compares every byte before reusing its digest and releases the buffer on close or recovery. Each primary snapshot encodes a repeated transformation vocabulary once and retains its order, enum types, complete history and strategy checksum. Large buffers live under `replay/` and `outputs/`. For supported non-overlapping strided views with verified zero padding, the writer saves the logical bytes plus the layout needed to reconstruct the original allocation. Unproven layouts or nonzero padding retain the original bytes. Keep the **entire item directory** together.

Format 3 can also compress large buffers with biased high bytes, such as saved float64 upstream gradients. For an eligible 1–32 MiB buffer with a whole number of eight-byte words, the writer can separate byte positions and Huffman-code the last two planes. It uses this encoding only when the complete frame saves over 6.25% of the original bytes. The reader recognizes the versioned frame, bounds its decoded length, restores all eight bytes of every word and verifies the original SHA-256. The operation treats tensor data as bytes, including NaN payloads and signed zeros. Replay still uses the recorded gradient values. Use the matching Mirage revision to read new campaigns. The reader also accepts earlier raw and zlib buffers.

For a buffer larger than 32 MiB the writer can store the first four bytes of every eight-byte word when the other four bytes are all zero. An aligned sample estimates whether this will save space. The encoder checks **every word** before publishing this format. Even a single sign bit in the omitted half forces a lossless fallback. The reader derives the full size from the stored body, restores the omitted bytes and verifies the original SHA-256. Both encoding and reconstruction process the words in pages. Portable input files keep their existing byte format. Workers check the full file hash before decoding and report actual bytes processed during large reads and source hashing.

After a worker exits and the supervisor validates its final item, byte-identical external buffers of at least 256 KiB can share a read-only inode within that campaign. The supervisor takes the item lease without waiting and verifies the SHA-256 of each substitute before replacing a file. Busy items stay separate. The optional `.buffers/` directory is a hard-link index. Workers do not use the index, and replay needs only the files inside the item directory. Logs, learned state, claims, checkpoints, summaries and completion markers stay private. If hard links are unavailable, files stay separate. Use one `du` invocation on the campaign root to count physical storage. Summing independent per-item measurements counts shared buffers more than once. Preserve hard links when copying a complete campaign. Unlinking an index entry is safe. Never change permissions and overwrite a buffer in place, since damage to a shared inode affects every linked item.

The first native Centaur output comparison switches the worker's progress clock to `comparison`. Each returned `compare_two` call reports a distinct output ordinal. These live signals do not create extra journal entries or verdicts. A long tuple can still be making progress while the latest committed event is a device completion. An individual stalled comparison remains subject to the full phase deadline, even while heartbeats continue. For interrupted comparisons use the supervisor record and the durable CO evidence. Never infer a verdict from a progress signal.

To check progress, submit `mirage_cli status "$ROOT"` and read its job log. For programmatic access, open [FileJournal](../src/mirage/storage/journal.py) in read-only mode, call `verify_binding(item_id, campaign_sha256)`, iterate over `events()` for metadata and use `load(tuple(event["key"]))` for a complete record. Direct text searches of the JSONL files cannot count events. The reader checks the commit chain, referenced files and committed log offsets. It also supports formats 1 and 2. A resumed item keeps its existing format and requires the matching frozen environment.

| Checkpoint | Purpose |
| --- | --- |
| `checkpoints/HEAD` | An atomically renamed manifest at a new writer generation, an oversized manifest or finalization. Format 2 also uses this file on a log switch. Reading this file alone can undercount live progress. |
| `checkpoints/heads` | Two alternating checksummed pages for intervening commits. The anchor hash ties the pages to their generation and stream. |
| `checkpoints/history` | A 37-byte entry per commit with its log, length and chain hash. The reader checks each entry against the log record. |

A writer holds the item and publication locks until handoff. It rechecks ownership, syncs new data and publishes the manifest before recording its history entry. On restart the writer can repair an interrupted final history entry from a verified manifest. A missing earlier entry or a rollback of a confirmed commit blocks recovery. Preserve the files for investigation if verification fails.

## 6. Analyze and reproduce selected observations

```bash
mirage_cli analyze "$ROOT" --output "$BASE/initial-report.json"
```

Read `items[ITEM].cases` in the report to obtain the exact JSON string in `id`. The RQ1 section reports per-API matched CO budgets and defect unions. RQ2 separates CO, forward and backward sources. The two offline configurations have no measured runtime. RQ3 search summaries and each primary's twelve coverage ratios retain their respective denominators. JSON `null` represents an unavailable ratio or measurement. Phase times can overlap. A completed worker measures checkpoint writes through durable publication before it builds its final summary. Earlier interrupted workers contribute only the time recorded before each event's own log sync. Treat checkpoint costs in interrupted histories as lower bounds. The submission clock includes finalization.

```bash
ITEM=2.15.0/mirage/torch.matmul
: "${CASE_ID:?Use the full id string of the selected recorded case}"
mirage_cli replay "$ROOT" --item "$ITEM" \
    --case-id "$CASE_ID" --output "$BASE/triage-01.json"
```

Replay selects the recorded worker Python and verifies its build, environment, corpus, policy and journal. It reconstructs the chosen attempt with saved arguments and alias placements. It uses the recorded upstream tensors without searching or updating the original history.

Review each discrepancy for validity, reproducibility, numerical variation and integration errors. For confirmed observations, supply a JSONL file with one row per supporting source. Use the original campaign `item` and `case_id`, a stable underlying `bug` ID, a `source` of `co`, `forward` or `backward`, and Boolean fields `confirmed`, `reproduced`, `historical` and `replay_only`. Only reproduced and confirmed observations with a matching recorded anomaly contribute. Replay-only discoveries do not contribute to campaign findings.

```bash
mirage_cli analyze "$ROOT" --confirmations "$BASE/reviewed.jsonl" \
    --output "$BASE/reviewed-report.json"
```
