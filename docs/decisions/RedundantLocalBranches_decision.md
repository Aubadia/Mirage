# Remove redundant local branches

- Request — Delete redundant branches.
- Inherited constraints — AGENTS.md requires preserving user edits and recording decisions. CONTRIBUTING.md defines the log location and checks.
- Decision — Limit cleanup to local branches outside worktrees whose entire history remains reachable from a retained local branch. Keep main, the active feature, experiment work and separate histories. For identical tips retain cluster-pilot and env-portability as descriptive names. Keep nf-eval-rqs even though its tree matches 5bb988af because the commits differ. Leave origin unchanged.

## Deleted local branches and retained history

- `codex/centaur-pilot` (f2cb8852) → `main`
- `feat/Prove-of-Concept` (2085344b) → `feat/POC-Training-State-Not-Loop`
- `ilsao/cluster-filter-6441` (dad347d6) → `ilsao/cluster-pilot-6441`
- `ilsao/cluster-parallel-03f7` (61c86780) → `ilsao/nf-eval-rqs-9f9d`
- `ilsao/cluster-recovery-257e` (f13e8aef) → `ilsao/cluster-pilot-6441`
- `ilsao/cluster-resources-257e` (f13e8aef) → `ilsao/cluster-pilot-6441`
- `ilsao/env-container-76b2` (ff0c9da5) → `ilsao/env-portability-4c5e`
- `ilsao/env-native-76b2` (ff0c9da5) → `ilsao/env-portability-4c5e`
- `ilsao/env-trust-4c5e` (10cd11fb) → `ilsao/env-portability-4c5e`
- `ilsao/experiment-logging-6084` (65e863e2) → `feat/NablaFuzz`
- `ilsao/grafana-authorization-32` (92cb895c) → `feat/NablaFuzz`
- `ilsao/log-accept-e243` (5bb988af) → `feat/NablaFuzz`
- `ilsao/log-auth-a243` (92cb895c) → `feat/NablaFuzz`
- `ilsao/log-delivery-0122` (e66cca7d) → `feat/NablaFuzz`
- `ilsao/log-science-0122` (e66cca7d) → `feat/NablaFuzz`
- `ilsao/nf-accept-fd48` (61c86780) → `ilsao/nf-eval-rqs-9f9d`
- `ilsao/nf-evaluation-3297` (377f4c37) → `feat/NablaFuzz`
- `ilsao/rq-cost-535e` (0ee9c677) → `ilsao/nf-eval-rqs-9f9d`
- `ilsao/rq-coverage-535e` (0ee9c677) → `ilsao/nf-eval-rqs-9f9d`
- `ilsao/rq-method-535e` (0ee9c677) → `ilsao/nf-eval-rqs-9f9d`

## Verification

- Checked ancestry with `git merge-base --is-ancestor` before deleting 20 refs with `git update-ref --stdin`. The transaction checked both retained and deleted tips.
- `git rev-list <deleted tips> --not --branches` returned no commits. `git branch` showed the expected 11 of 31 branches. `git worktree list --porcelain` matched before and after cleanup. `git status --short` preserved six existing changes.
- No runtime entry points or experiment artifacts changed. Unit and E2E tests do not exercise Git ref cleanup.
