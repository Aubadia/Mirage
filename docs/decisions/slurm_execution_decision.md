# Slurm execution decisions

## Explicit user requirements

The user works on both Nano4 and a local computer. Submit all compute-intensive work on a Slurm system through `sbatch`, including CPU-only tasks. The user provided the Nano4 template and authorized `h200_256gpu` for the research jobs.

## Inherited constraints

The [parallel execution specification](../../specs/parallel_execution.md) assigns a queue to a node task and one internal step to each GPU. Keep that separation in the [batch launcher](../../scripts/nano4.sbatch).

## Retrospective decisions and evidence

- A login shell may lack a job ID. Check for `sbatch`, `SLURM_CLUSTER_NAME` and `SLURM_JOB_ID`. [Agent instructions](../../AGENTS.md#local-and-slurm-execution) allow lightweight editing, syntax checks and monitoring on login nodes. Failed submission leaves heavy work off the login node. Without Slurm, local resource limits apply.
- Keep account `ACD115198`, partition `8gpus`, one node, eight CPUs, one GPU and four hours as Nano4 template defaults. Override resources and partition on submission. Using an exit trap records elapsed time on failure as well as success. No change to the research matrix follows from a resource override.
- The [audit](repository_audit_decision.md) added the auxiliary CLI route to the same script. On Nano4 `/usr/bin/sbatch` was present with both environment variables unset. Jobs `1046165` and `1046166` exercised CPU-only commands, and `1046225` ran the full test suite in a GPU allocation. The non-Slurm host was unavailable for a separate live check. No resource choice remains pending for development.
