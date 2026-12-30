# Use English pseudocode in the NablaFuzz guide

The user allowed English pseudocode following the Traditional Chinese guide. I chose to translate all seven algorithm blocks consistently. The earlier request for accessible definitions and high-level explanations still applies. AGENTS.md requires scoped edits, a decision log and validation. Keep the Chinese prose, diagrams, shell examples, directory tree and CSV layout unchanged.

Python compared the four Markdown files with 41f2479e and verified that only the seven pseudocode blocks changed and none retained Chinese text. The main loop, generation, comparison, second-order, filtering, scheduling and logging steps retain their branch order and result labels. All 82 links and three Mermaid diagrams passed the guide checks. This translation does not affect executable entry points, so no unit tests, E2E tests or experiments were run.
