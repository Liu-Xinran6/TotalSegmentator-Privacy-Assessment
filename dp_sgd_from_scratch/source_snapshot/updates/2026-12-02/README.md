# D1.2 — DP-SGD incremental team review (2026-12-02)

**Internal review only. Not a public release or certified DP implementation.** This is an additive update to `D1_2_DP_SGD_Team_Review`, the earlier snapshot through N200 K4. Retain the original directory, code snapshots, manifests and experiment table unchanged. Extract this folder under `D1_2_DP_SGD_Team_Review/updates/2026-12-02/` in the authorized private project repository (copy the folder contents, not the ZIP). Review permissions and staged files before committing. Original source snapshots include HPC project-relative paths, protocol fingerprints and some project account references; do not publish publicly without a separate redaction and authorization review.

## New experiments

| Source directory under experiments/ | Purpose | Status |
|---|---|---|
| `D1_dp_noise_diagnostic_v1` | Lower sigma by relaxing epsilon to about 8 | Completed, aggregate in CSV |
| `D1_dp_liver_only_diagnostic_v1` | Binary liver task and liver-targeted foreground sampling | Completed, aggregate in CSV |
| `D1_dp_liver_autos_v1` | Auto-S with gamma=.01 | Completed, aggregate in CSV |
| `D1_DP_Final_Experiments_v1` | K4 C=.25 control/DP; independent liver public pretraining and head-only fine-tuning | C=.25 reported complete; own transfer outcome not available in supplied records |

Hannah's transfer-learning code/results and final MIA are not included. They should be added by their owner after protocol and result verification. Do not equate the separate liver transfer protocol in this package with Hannah's experiment.

## Results and limitations

`experiment_summary_update.csv` is an allow-listed internal aggregate draft: four existing reference arms and six newer arms. The first eight rows are extracted from the P0 archive's recorded summary files. The two C=.25 rows use previously reported HPC aggregate results; the original new job summaries are not in the supplied archives, so independently confirm both values against authorized HPC records before committing. No raw JSON, per-scan measurements, gradient statistics, data-selection lists, validation curves, models or checkpoints are copied. Even aggregate metrics may require authorization; if not cleared, omit the CSV. Do not treat the reported privacy budgets as a release-wide guarantee. Liver positive-scan mean Dice and ten-organ mean Dice are different endpoints; task reduction also changes foreground sampling. Auto-S reuses the flat control as reference, not a separate Auto-S control. The epsilon=8 arm reuses the K1 control. Each configuration is exploratory and single-run; seeds/streams are independent across arms. No final MIA is established by these experiments.

## Review and reproduction

The four source directories are verbatim copies of the original archives. The three historical packages originate from `D1_DP_P0_Evidence_20261201_214317.zip`; the final pair originates from `D1_DP_Final_Experiments_v1.zip`. Original per-version manifests and included synthetic test records are retained. The wrapper `SHA256SUMS.txt` covers the additive package except itself. The final package includes `LOCAL_CPU_TESTS.txt` (historical 39-test run; not rerun here). Other tests are supplied as source; no new CPU/GPU verification or training was performed for this packaging step. Read each original README and use an isolated environment for each version; do not put conflicting modules on the same PYTHONPATH. Real-data runs require existing verified HPC dependencies, frozen protocols, preprocessed scans and authorized compute. Historical Slurm instructions are not portable launchers; do not submit new jobs just to review this bundle. See earlier snapshot for gradient diagnostic code and test runner.

```bash
# Run inside the extracted update directory, not the repository root.
sha256sum -c SHA256SUMS.txt
# Example synthetic tests (use a compatible isolated environment)
cd experiments/D1_DP_Final_Experiments_v1
sha256sum -c MANIFEST_SHA256.txt
python -m unittest discover -s tests -v
```

## Privacy and Git hygiene

The inherited `.gitignore` is copied into this update directory. Do not commit raw logs, data or scan IDs, frozen runtime protocols, restricted gradient metrics, checkpoint/weight files, membership labels, or generated pilot summaries. Ignore rules are not a security guarantee and do not remove previously tracked data. Review source content for permission, especially HPC identifiers and fingerprints. Source code is intended only for authorized teammates. Do not commit the archive itself. If public release is desired, create a separately reviewed redacted package instead of changing the historical files in place.

The reported DP accounting is conditional, scan-level, single-run, and excludes adaptive tuning, data-dependent selection, validation and cumulative release accounting; ordinary PRNG and finite precision limitations remain. No patient-level or end-to-end certified privacy is claimed.
