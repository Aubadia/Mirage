# Check NablaFuzz PyTorch pseudocode coverage by file

## Request and inherited constraints

The user wants every PyTorch-related file represented in pseudocode. The earlier instructions ask for readable Traditional Chinese explanations, terminology before use and high-level English pseudocode. AGENTS.md and CONTRIBUTING.md require a scoped diff, validation, review and a task log.

## Scope

Inventory the imported NablaFuzz files, including shared utilities, alternate implementations, setup, configuration, data and results. Keep a file index and group files that supply data to the same operation. Describe processing for data files instead of duplicating an algorithm once per collection. Distinguish the active experiment from support code and compare the guide with the tracked inventory. Do not change baseline code, data or Mirage behavior.

## Final coverage and verification

- The README links to files.md. Its index routes readers to four companion pages for execution, collection, argument generation and derivative checks. These interlinked pages are one documentation change. The index also covers the root README, requirements and confirmed-issue CSV plus the common restoration and lookup rules for the data files.
- Compared git ls-files against Markdown headings and indexed links. Of 45 files in NablaFuzz-PyTorch-Jax/src, 14 are JAX-only. All 31 remaining files (26 Python, five supporting) have a matching section with English pseudocode. Other framework trees have no additional PyTorch workflow. Generic Git ignore patterns are outside the scope.
- A temporary Node check using markdown-it, jsdom and github-slugger parsed nine pages. All 231 local links passed, including 36 heading links. The five new pages contain 48 English blocks. Mermaid parsed all three existing diagrams. Validation dependencies stayed outside the repository.
- Matched all 1,098 BSON files with metadata by name and collectionName, covering 2,196 files. Python checks reconfirmed 25,287 calls, the three sample records, 60 issue URLs totaling 77, the 37 log columns and flags in the guide for torch_test.py, torch_adtest.py and torch-diff-filter.py.
- Independent review corrected the mutate flag in testAPI, time_low and time_high names, filter arguments and the __init__ heading. git diff --cached --check and python3 scripts/repository_checks.py staged passed. The diff only adds the indexed guide, a README link and this log. No experimental artifacts changed or required cleanup. No open decisions.
- This is static documentation. No database restore, PyTorch experiments, Mirage unit or end-to-end tests were run. Optional and disconnected code paths are described from source, without claiming runtime success.
