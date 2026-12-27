# Source verification and provenance

This record documents earlier packaging stages. Directory names in the historical tables refer to the original archive paths, not the current layout. The latest status is in [Outstanding evidence](OUTSTANDING.md).

22 December 2026. All original files were copied byte-for-byte from supplied ZIP files.

| Input archive | Extracted location | Files | SHA-256 |
|---|---|---:|---|
| D1_extended_training_GitHub_review.zip | D1_extended_training | 41 | b461ed88d7dd2dacf402b04c94e87af28e6fd9324765d740444a3379a164f727 |
| D1_2_DP_SGD_Team_Review_v2.zip | D1_2_DP_SGD_Team_Review | 96 | 3d4aef49380a6716ae3b76eefae7206e9e0984ae3f979e3ff31f58e7ca171a3a |
| D1_2_DP_SGD_Incremental_Update_20261202(1).zip | D1_2_DP_SGD_Team_Review/updates/2026-12-02 | 64 | 3a983d2d171e6f52af8ab3beca6bb9d74cf99300a739a78b779b64f35430c288 |

## Historical checksums

All listed archive manifests were rechecked after extraction.

| Manifest (relative to repo root) | Entries checked |
|---|---:|
| D1_2_DP_SGD_Team_Review/SHA256SUMS.txt | 95 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_batch8_explore_v1/MANIFEST_SHA256.txt | 11 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_explore_100ep_v1/MANIFEST_SHA256.txt | 8 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_integration_v1/MANIFEST_SHA256.txt | 5 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_multipatch_v1/MANIFEST_SHA256.txt | 16 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_optimizer_ablation_v1/MANIFEST_SHA256.txt | 9 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_pilot_v1/MANIFEST_SHA256.txt | 7 |
| D1_2_DP_SGD_Team_Review/experiments/D1_dp_scaling_train_v1/MANIFEST_SHA256.txt | 12 |
| D1_2_DP_SGD_Team_Review/experiments/D1_gradient_diagnostic_v1/MANIFEST_SHA256.txt | 4 |
| D1_2_DP_SGD_Team_Review/experiments/D1_scaling_prepare_v1/MANIFEST_SHA256.txt | 4 |
| D1_2_DP_SGD_Team_Review/updates/2026-12-02/SHA256SUMS.txt | 63 |
| D1_2_DP_SGD_Team_Review/updates/2026-12-02/experiments/D1_DP_Final_Experiments_v1/MANIFEST_SHA256.txt | 29 |
| D1_2_DP_SGD_Team_Review/updates/2026-12-02/experiments/D1_dp_liver_autos_v1/MANIFEST_SHA256.txt | 10 |
| D1_2_DP_SGD_Team_Review/updates/2026-12-02/experiments/D1_dp_liver_only_diagnostic_v1/MANIFEST_SHA256.txt | 9 |
| D1_2_DP_SGD_Team_Review/updates/2026-12-02/experiments/D1_dp_noise_diagnostic_v1/MANIFEST_SHA256.txt | 8 |
| D1_extended_training/MANIFEST_SHA256.txt | 40 |

Source file extensions and obvious credential patterns were screened; no unexpected disallowed types or matched credential patterns were found. This is not a complete privacy audit. Original project-relative paths or configuration fingerprints may remain. Authorization and staged-file review are still required.

The DP-SGD tests were not rerun here: torch and Opacus are unavailable in this environment. Original synthetic test records retained. No HPC or GitHub live access was available.

## Re-executed local check

PASS: aggregate consistency and early-stopping replay on a disposable copy using installed NumPy, pandas and Matplotlib. The regenerated five aggregate CSV files matched the supplied results within numerical tolerance. All 72 validation records, 162 attack records, and 24 paired comparisons were processed. Selected epochs 450/350/275; stop triggers 525/425/350. Historical figure bytes were not overwritten. This is not a fresh model training or online stopping test.

All new documentation relative links were checked. The read-only HPC filename-discovery script passed Bash syntax checking and a synthetic directory-tree test (never run against actual HPC here).

## Addendum: v2 source retrieval and local verification

- D1_early_stopping_v2_GitHub.zip: 40f60d856202ce2e63d17870d8d6862fcac61a4c580218e0d7fa88433e372194
- code_early_stopping_v2.zip: 04a085fab3681c865b4dcd0e0e1efca57d2e0cac8a1d067fddb3008c8a8e91f2
- D1_DP_P0_Model_Dependencies (1).zip: a70b7aa285a64c09cc0d19b465d76469e1e43e90dca2b7f7febef19fd7101b98
- d1_reproducibility_scripts (1).zip: 557f29e49f487632d94f7672d0ac1bbeb91f67f7430bba2d4ce56f30ff11c71b

All 14 original early-stopping source/fixture files and all three original model
dependency files were copied byte-for-byte. Three non-cache files from the separate
code_early_stopping_v2 ZIP matched the copies in the first ZIP; the duplicate
and its one compiled cache were excluded. The two reconstructed analysis Python
files are also unchanged. Their historical README had one explicit HPC account
replaced with YOUR_APPROVED_HPC_ACCOUNT; source history and commands otherwise
preserved. New scoped ignore rules and checksum manifests were added, not placed
over the original snapshots.

**Rerun:** nine v2 automated tests passed (8 early-stopping and 1 log integration).
All three source provenance hashes matched. Regeneration against the supplied
base trainer produced the three expected files byte-for-byte. All three model
dependency hashes matched the DP final experiment's expected hashes and the
three split aggregate fixtures matched earlier data. All newly supplied Python
sources compiled. Original GPU training or online execution result not rerun
or independently substantiated. Historical 250/300-epoch analysis scripts
were reconstructed from logs and not re-executed here. Model-release D2 and
telemetry remain missing from these archives.

## Addendum: earlier 300-epoch D1 archive

- medical-segmentation-membership-inference_GitHub_Ready.zip: 0601b3ed740f5f35a8d96744e950e2387c7b8da921f2055926a272bbfaa1a18b.
- d1_reproducibility_scripts.zip: 557f29e49f487632d94f7672d0ac1bbeb91f67f7430bba2d4ce56f30ff11c71b.

The 24 files in the MIA archive were copied byte-for-byte; all 23 checksum
entries verified. Its two reconstructed private-analysis scripts are identical
to the previously included historical-analysis scripts. The new
d1_reproducibility_scripts.zip is a byte-identical duplicate of the earlier
uploaded (1) ZIP, so no additional copy of that archive was imported.
Local aggregate check passed and four figures regenerated in a disposable copy.
No original training, private data analysis, or D2 implementation verification
was performed. Neither newly supplied archive contains a D2 release builder
or the four D2 regression tests.

## Addendum: recovered D2 source and official-model evidence

See [D2 source verification](../model_release/SOURCE_VERIFICATION.md).
The four original D2 code files are now present from training_privacy.zip.
The historical audit tables, redacted inference-equivalence record and the
historical four-pass test transcript are included. Artifact comparison was
recomputed locally and matched, and a standalone synthetic scanner check passed.
Full D2 pytest and official inference were not repeated due to missing local
dependencies and model weights. Raw CT, segmentation, debug metadata, fingerprint,
installation config, progress plot and the original absolute paths were excluded.
The audit's KiB numbers reconcile exactly to the rounded decimal MB values.
Earlier missing-D2 status in the historical packaging summaries is superseded.
