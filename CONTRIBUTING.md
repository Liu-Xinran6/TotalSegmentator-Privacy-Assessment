# Adding a team contribution

Use the component directory linked from the root README, rather than adding an unrelated repository dump. Keep the implementation and test files with a concise README containing:

1. Report section / issue, author or relevant contributor(s), original repository URL, branch and exact commit (as available).
2. Environment (Python and core dependency versions), installation and commands; any external model/data dependencies, version, expected input paths and split provenance.
3. Automated privacy tests and actual before/after output if applicable, or an experiment command and reviewed aggregate result.
4. Limitations, residual risks, and whether a validation run was reproduced or merely documented.

For missing modules, replace their placeholder README after the corresponding contributor supplies the materials; never invent metrics or claim a test passed because the file exists.

Only copy materials the team is authorized to publish. Do not add raw medical data, private identifiers, model weights, per-record membership results, or local configuration. Remove notebook outputs, inspect the staged diff and check author/upstream license permissions before public access. If in doubt, keep the repository private. Retain the original research branches and contributor attribution where available. Do not overwrite another contributor's code.

Use new commits or branches for changes and update the root README status. The supplied snapshot checksum records the initial packaged files; new team changes will naturally alter that snapshot. See the packaging notes before regenerating manifests.
