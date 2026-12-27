# Outstanding evidence and limitations

The package is organized for review and private-repository upload. It is not a
claim that every experimental result has been independently reproduced.

| Item | Status / next action |
|---|---|
| Telemetry and other inference safeguards | Add the applicable original implementation, test and reproduction links to the team reproducibility index. Not included here. |
| Online early stopping | The v2 implementation and automated verification are included. Retrieve the original Split 1 selection JSON or reviewed aggregate online-training log from HPC; do not substitute a replay. |
| Lower clipping threshold (C=0.25) | Cross-check the original run summaries and source/parameter provenance with the reported incremental aggregates. |
| Scratch DP experiments | Historical mechanism-test logs supplied; run tests in a compatible PyTorch environment if needed. Full preprocessing, frozen protocols, data and attack sources are not all supplied. |
| Model release | Original recovered source and historical four-pass transcript included. Full pytest and Task 297 inference not repeated during packaging; use the documented trusted inputs and separate output path. |
| Supporting MIA | Reproduced aggregate consistency checks only; does not replace the main pooled MIA baseline or calibrated transfer-learning evaluation. |
| Other team experiments | Link the corresponding authors' code and evidence separately. |

Do not treat these as reasons to relabel an unverified result as verified.
No additional private-data training or GitHub push was performed during
reorganization. Review code, metadata and aggregate outputs for authorization
before staging to the private repository.
