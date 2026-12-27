# TotalSegmentator — Privacy Impact Assessment

**Group 38 · Privacy and Big Data (H00Y3a) · KU Leuven · 2026–2027**

Source code, privacy regression tests, experiment configurations and reviewed aggregate results supporting the final PIA report. The assessment covers local inference, model training and model distribution. It is a research proof of concept, not a production deployment or a claim that TotalSegmentator is anonymous, clinically validated or patient-level differentially private.

## Repository index

| Report section / issue | Module | Status |
| --- | --- | --- |
| 3.1 / A — default telemetry and linkability | [Inference: telemetry](inference_privacy/telemetry/) | Patch and four focused tests supplied |
| 3.2 / B — DICOM identifiers and temporary files | [Inference: DICOM](inference_privacy/dicom/) | Patch and two tests supplied |
| 3.3–3.4 / C — shareable run reports | [Inference: run reports](inference_privacy/run_reports/) | One historical path test supplied; final patch and final three-test suite pending |
| 4.1 / Issue 1 — artifact inspection | [Model artifact audit](model_artifact_audit/) | Recovered scanner available; original four-scenario audit evidence pending |
| 4.2 / Issue 2 — membership inference | [Membership inference](membership_inference/) | Xinran's supporting experiment supplied; main pooled baseline pending |
| 5.1 / Issue 1 — privacy-aware model release | [Model release](model_release/) | Recovered implementation, four historical tests and aggregate official-model results |
| 5.2 — Early stopping | [Early stopping](early_stopping/) | Three replays, online implementation and nine tests; original online-run evidence outstanding |
| 5.3 — DP-SGD from scratch | [DP-SGD](dp_sgd_from_scratch/) | Archived implementations, ablations, synthetic tests and aggregate results |
| 5.4 — DP transfer learning and calibrated MIA | [DP transfer learning](dp_transfer_learning/) | Reserved for Hannah's code and evaluation |
| 5.5 — Federated learning | [Federated learning](federated_learning/) | Reserved for exploratory experiment and evidence |
| 1–2, 5.5 — Architecture | [Diagrams and exploration](docs/) | Optional background; not test evidence |

## Reproduce the results

Start with the README in each module. Training modules use distinct environments and repeated historical module names, so **do not run a recursive pytest across the entire repository**. No CT volumes, weights or identifiable membership lists are supplied. Use authorized local copies of the original public data, trusted upstream weights, and the documented split protocols where required. The source of the full baseline MIA, exact inference checkout, and some underlying run records still need to be supplied by the team.

- [Inference regression test instructions](inference_privacy/README.md): test the baseline and patched upstream checkout separately.
- [Early stopping](early_stopping/README.md): aggregate replay and dependency-free unittest suite.
- [DP-SGD](dp_sgd_from_scratch/README.md): mechanism tests by experiment version; full training needs a compatible environment and datasets.
- [Model release](model_release/README.md): synthetic tests and official reference CT verification.

To check the archive integrity and syntax without installing ML dependencies:

```bash
python scripts/verify_snapshot.py
```

See [verification and outstanding evidence](provenance/PACKAGING_NOTES.md) for what was actually checked. A missing test or placeholder is not a passed test. The report's nine inference-stage regression tests (4 A, 2 B, 3 C) have not all been supplied in this snapshot.

## Sources and contribution

The evaluated application is [TotalSegmentator](https://github.com/wasserth/TotalSegmentator), based on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). Team members should record the original repository/branch/commit for their modules and exact dataset version, environment, commands, and aggregate outputs. See [Contributing](CONTRIBUTING.md) and [source provenance](provenance/).

The supplied historical research package remains traceable by its original checksums; packaging changes are documented separately. Upstream code and weights retain their original terms. No new blanket license is asserted for all contributions. Review author permissions, upstream licensing and the staged contents before making a repository public.

## Privacy and release

Only reviewed code, synthetic fixtures, and aggregate evidence belong here. Do not commit raw CTs, DICOM files, checkpoints, per-scan scores, membership labels, configuration files containing identifiers, internal paths, credentials, or unreviewed output. The ignore rules are a precaution, not a substitute for review. Public release does not imply a formal privacy audit.
