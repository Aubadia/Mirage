# Import NablaFuzz

The user requested a Git subtree from https://github.com/ise-uiuc/NablaFuzz under baseline.
AGENTS.md and CONTRIBUTING.md require a decision log and validation before committing.

I chose baseline/NablaFuzz to leave room for other baselines and the upstream default branch main with --squash to keep Mirage history compact. This imports source only and leaves Mirage entry points and dependencies unchanged.

Git 2.47.3 lacked git-subtree. I used Git's v2.47.3 contrib/subtree/git-subtree.sh temporarily, changing only the initial squash subject to satisfy scripts/repository_checks.py. No persistent Git configuration changed.

The staged repository check passed on the prospective import. git subtree add --prefix=baseline/NablaFuzz --squash at b65693b00229c34e4f193e7f25ef70bb7f17ae5c created squash 364fbe99 and merge 92e09126. git diff --exit-code between the upstream tree and HEAD:baseline/NablaFuzz passed for all 7,896 files. The import preserves upstream research artifacts. No runtime integration or experiment changes were requested, so Mirage unit and E2E tests and upstream programs were not run.
