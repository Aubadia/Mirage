# Mirage

Mirage is a research project for testing deep learning framework correctness across tensor representations.

## Install from source

Install uv using the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/). Clone or download this repository, open a terminal in its root, and run the following commands.

```sh
uv python install 3.14
uv sync --locked --no-dev --no-editable
uv run --no-sync mirage
```

uv creates the project environment from the lockfile.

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

Read the [Nano4 runbook](docs/milestone.md) for the two worker environments, pinned Centaur inputs, compatibility checks, pilot stages, Slurm submissions, recovery and analysis. The [batch template](scripts/nano4.sbatch) takes a frozen campaign directory. Only submit it on the cluster.

```sh
uv run --no-sync mirage --help
uv run --no-sync mirage init /path/to/new/setup --apis /path/to/centaur/torch_apis.txt
```

`init` writes editable settings. It does not load a corpus or run a target. The [milestone](specs/milestone.md) and [parallel execution](specs/parallel_execution.md) specifications define the evaluation and counting rules.

For the development environment, CI checks, and test tools, see [CONTRIBUTING.md](CONTRIBUTING.md).
