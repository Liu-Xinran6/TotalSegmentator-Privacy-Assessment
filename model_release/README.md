# D2 / report Issue 1 — Privacy-aware TotalSegmentator model release

**Original recovered Windows implementation and historical official-model evidence.**
This module is intended for the existing authorized private team repository. The
workflow builds on the team's artifact-audit scripts. Four Python files were
recovered byte-for-byte from training_privacy.zip. No patient images, segmentation
outputs, checkpoints, raw debug/fingerprint files, or installation config are
redistributed.

## Files

| File | Purpose |
|---|---|
| minimal_release.py | Build inference-only package, remove extra checkpoint keys, reject detectable identifiers/internal paths, compare original/minimal segmentation |
| scan_artifacts.py | Heuristic artifact inspection with redacted path examples |
| compare_audits.py | Compare retained/dropped artifact categories across releases |
| test_training_privacy_release_review.py | Four synthetic regression tests |
| evidence/ | Reviewed aggregate audit CSVs and Markdown, redacted official validation log, derived result summary and historical test evidence |
| requirements.txt | Minimal Python dependencies for review/testing; exact torch/TotalSegmentator versions are not certified |
| SOURCE_VERIFICATION.md | Historical and current verification, source hashes and exclusions |

## Synthetic regression tests

From this directory, in an isolated compatible Python environment:

    python -m pytest test_training_privacy_release_review.py -v

Historical terminal evidence: **4 passed in 2.73 s**, Windows Python 3.11.17,
pytest 9.1.1. The source tests cover weights preservation/removal of optimizer
and log state, rejection of a release containing synthetic IDs/paths, nonzero
failure on a changed prediction, and masking another host's private path.

The original test docstrings state some tests expected to fail on the reviewed
pre-mitigation version; the recovered implementation and historical terminal
result show the post-mitigation state. Do not treat those docstrings as freshly
executed before/after counts. No pre-mitigation run record is supplied here.

This packaging session compiled all four Python sources, re-executed the artifact
comparison (both output tables matched), and ran a standalone synthetic
scanner-masking check. It did NOT rerun the four pytest tests or official model
inference because torch, pytest and nibabel are not installed locally.

## Official-model reproduction

Use the trusted official Task 297 TotalSegmentator total --fast package
(Dataset297_TotalSegmentator_total_3mm_1559subj) and the original repository's
authorized example_ct.nii.gz. Keep these files outside Git. Record the original
official source/version and local package hash for the run, if available.
Do not download or load untrusted checkpoints: the original implementation calls
torch.load(weights_only=False), which can execute code in a malicious pickle.

Example PowerShell commands (replace placeholders with confirmed paths first):

    $original = "D:/path/to/official/Dataset297_TotalSegmentator_total_3mm_1559subj"
    $output = "D:/path/to/new_empty_output_parent"
    $ct = "D:/path/to/official/example_ct.nii.gz"
    python minimal_release.py --src $original --dst $output --verify_ct $ct

Always use a **new output parent distinct from the original directory**. The
historical implementation appends the source dataset folder name to --dst and
deletes a pre-existing destination folder. Never set the source equal to the
destination or point the destination inside a folder containing valued files.
Use explicit paths because the source's default paths refer to the old repository
layout. Do not use --no_verify if reproducing the reported inference-integrity check.

After a successful run the package can be audited in a fresh external directory:

    $minimal = Join-Path $output (Split-Path $original -Leaf)
    $auditDir = "D:/path/to/new_audit_dir"
    python scan_artifacts.py $original --label original --out_dir $auditDir
    python scan_artifacts.py $minimal --label minimal --out_dir $auditDir
    python compare_audits.py --out_dir $auditDir --labels original,minimal

Use --n_cases 1559 for a separate count-based fingerprint scan if needed;
the historical audit tables have an empty per_case column, whereas direct
inspection of the recovered fingerprint JSON independently confirms 1559 entries
each for shapes_after_crop and spacings. Do not publish the fingerprint values.
Review all generated audit outputs for disclosure before moving them to Git.

## Observed results (historical run)

| Measurement | Original | Minimal |
|---|---:|---:|
| Checkpoint size (decimal MB) | 164.9 | 66.5 |
| Identified structures | 61 | 61 |
| Labelled voxels | 347,244 | 347,244 |

Differing predictions: 0 / 1,380,064 voxels for the reference CT.
The audit comparison is reproduced in evidence/audit_comparison.md.

**Unit reconciliation:** the scanner stores bytes / 1024 in the column size_kb,
i.e. KiB rather than decimal kB. The checkpoint values 161073.5 and 64927.5 KiB
convert to 164.939264 and 66.485760 decimal MB, respectively (approximate because
the audit value was rounded). Thus the historical 161 and 65 figures can arise
by dividing the KiB numbers by 1000 and labeling them MB. The builder directly
uses bytes / 1e6. Use **164.9 MB to 66.5 MB (59.7%)** consistently in the report.
The actual byte lengths/hash of the original and stripped weights have not been
recomputed here; another independently audited model/version should not be assumed
identical solely from rounded sizes.

## Scope and limits

The allowlist retains network_weights, init_args, trainer_name, and
inference_allowed_mirroring_axes, not weights alone. The scanner detects
recognizable cases and selected identifier/path patterns; it is a heuristic,
not anonymization or a complete privacy guarantee. Release minimization leaves
membership leakage inside the weights untouched. One reference CT with identical
voxel predictions does not demonstrate clinical equivalence for all inputs.

The builder deletes the output on detected unsafe retained files. Verification
raises an exception on prediction mismatch, but an output directory can still
exist after a verification failure. Treat any nonzero exit or unfinished
verification as a blocked release; do not upload its output. Integration into
a publication workflow is recommended, not established by this prototype.
Inspect file permissions, inputs and outputs before release.
