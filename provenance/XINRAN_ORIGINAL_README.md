# Xinran — PIA reproducibility materials

Group 38 | TotalSegmentator | Final report

This folder documents my implementation and evaluation of privacy mitigations.
It is intended for the authorized private project repository, under
`reproducibility/xinran/`. The original source snapshots and their checksums
are preserved.

## Experiments and reproduction

| Report section | Module | Evidence and reproduction status |
|---|---|---|
| 5.1 — Model release | [Model release](model_release/README.md) | Four historical regression tests passed; identical predictions on one official reference CT. Audit comparison reproduced. |
| 5.2 / D.3 — Early stopping | [Early stopping](early_stopping/README.md) | Three 600-epoch replays reproduced; nine v2 unit/integration tests passed locally. Original Split 1 online-run evidence pending. |
| 5.3 / D.4 — DP-SGD from scratch | [DP-SGD](dp_sgd_from_scratch/README.md) | Mechanism, tests, configurations and aggregate results; archived tests not rerun here. One clipping ablation requires source reconciliation. |
| Supporting D1 experiments | [Historical MIA comparison](supporting_mia/README.md) | Aggregate checks reproduced; distinct from the main pooled MIA experiment in Section 4.2. |

Each module README identifies the source, expected outputs, tests and reproduction
commands. Historical code/version identifiers have intentionally been retained
inside the source snapshots so that imports, configurations and checksums remain
traceable.

## Verification and prerequisites

- [Outstanding evidence and limitations](provenance/OUTSTANDING.md)
- [Source provenance and historical checks](provenance/SOURCE_VERIFICATION.md)
- [Package checksums](provenance/PACKAGE_SHA256.txt): from this folder, run
  `sha256sum -c provenance/PACKAGE_SHA256.txt`.
- Use isolated environments as documented; the full training runs require
  authorized datasets, frozen splits and additional upstream dependencies.

No patient scans, model weights, raw per-scan scores or membership lists are
included. Do not upload unreviewed output files, sensitive configurations or
data. Review staged files and repository authorization before committing.
This evidence does not establish a formal end-to-end privacy guarantee, a
patient-level DP guarantee or clinical equivalence. Hannah's transfer-learning
experiments and the team inference-stage regression tests are outside this
package; link those separately from the team reproducibility index.
