# Mirage

Mirage is a research project for testing deep learning framework correctness across tensor representations.

## Install from source

Install uv using the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/). Clone or download this repository, open a terminal in its root, and run the following commands.

```sh
uv python install 3.14
uv sync --locked --no-dev
uv run --no-sync mirage
```

uv creates an editable environment from the lockfile. Re-sync after changing branches or dependencies. For a non-editable installation, run `uv sync --locked --no-dev --no-editable --reinstall-package mirage` after every source change. On a Slurm system, submit compute-intensive work with `sbatch` as described in the [execution rules](AGENTS.md#local-and-slurm-execution).

## Code layout

| Package | Responsibility |
| --- | --- |
| [`mirage.centaur`](src/mirage/centaur/) | Corpus preparation, Centaur adapter, execution capture and replay |
| [`mirage.mutation`](src/mirage/mutation/) | Tensor state, alias groups, transformations, search and coverage |
| [`mirage.oracle`](src/mirage/oracle/) | Reference selection, gradient collection and representation comparisons |
| [`mirage.cluster`](src/mirage/cluster/) | Campaign planning, pilot decisions, Slurm scheduling and isolated workers |
| [`mirage.storage`](src/mirage/storage/) | Portable snapshots, events and durable journals |

The [package root](src/mirage/) contains the CLI, shared contracts, errors and analysis. Use the grouped paths for new imports. Existing imports such as `from mirage.engine import Engine` still resolve to the same implementation as `from mirage.mutation.engine import Engine`.

## Prepare the milestone

The milestone uses the [pinned Centaur revision](src/mirage/centaur/REVISION). Each release runs the unmutated Centaur baseline, the adaptive `mirage` strategy and six [search controls](specs/parallel_execution.md#configurations). The two Oracle ablations are computed offline from the `mirage` traces.

Read the [Nano4 runbook](docs/milestone.md) for the two worker environments, compatibility checks, pilot stages, Slurm submissions, recovery and analysis. The [batch template](scripts/nano4.sbatch) takes an absolute frozen campaign directory or `--cli` and a preparation, reporting or replay command. Both the installed command and `python -m mirage` use [the same CLI](src/mirage/cli.py).

```sh
uv run --no-sync mirage --help
uv run --no-sync mirage init /path/to/new/setup --apis /path/to/centaur/torch_apis.txt --output-root /path/to/shared/runs
```

`init` writes editable settings. Without `--apis` it creates a single `torch.matmul` example. Without `--output-root` it selects `runs/` under the setup directory. It does not load a corpus or run a target. The [milestone](specs/milestone.md) and [parallel execution](specs/parallel_execution.md) specifications define the evaluation and counting rules.

For the development environment, CI checks, and test tools, see [CONTRIBUTING.md](CONTRIBUTING.md).
