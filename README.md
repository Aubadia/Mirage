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

## Prepare the milestone

Read the [Nano4 runbook](docs/milestone.md) for the two worker environments, pinned Centaur inputs, compatibility checks, pilot stages, Slurm submissions, recovery and analysis. The [batch template](scripts/nano4.sbatch) takes a frozen campaign directory. Only submit it on the cluster.

```sh
uv run --no-sync mirage --help
uv run --no-sync mirage init /path/to/new/setup --apis /path/to/centaur/torch_apis.txt
```

`init` writes editable settings. It does not load a corpus or run a target. The [milestone](specs/milestone.md) and [parallel execution](specs/parallel_execution.md) specifications define the evaluation and counting rules.

For the development environment, CI checks, and test tools, see [CONTRIBUTING.md](CONTRIBUTING.md).
