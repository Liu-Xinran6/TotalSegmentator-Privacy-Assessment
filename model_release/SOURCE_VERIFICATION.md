# Source and evidence verification (22 December 2026)

This is the actual recovered historical source, not a reconstruction. All four
Python files were copied from the supplied training_privacy.zip without edits.
The separately uploaded compare_audits.py matched exactly. Source archive SHA-256:
b6631494c7a59a437976380e1884707b482c1887d66c103b6bd05f9ff9992dea

| Original source file | SHA-256 |
|---|---|
| compare_audits.py | f19f3911353d70aa7e5b6d2e54ee85b6b47d7401126fe5a356d37324a575c723 |
| minimal_release.py | 0bbb6e189ae8712d5a19a3cf48c0d624c319556169bca880179fef5485189671 |
| scan_artifacts.py | bf590067466abbb04de77fdd474ebca8f12a5ae2d81490f71aa806e7d28663cb |
| test_training_privacy_release_review.py | 1fa171a33f9df59feee9e2c247bdeb03f635c584aaf18f56bf0d7fbd1843f518 |

## Historical evidence and verification performed in this review

- Original audit_original.csv, audit_minimal.csv, audit_comparison.csv and
  audit_comparison.md retain their exact uploaded bytes. The file names are
  release-relative; host findings are generic labels and the only path example
  is a redaction placeholder.
- real_model_validation_redacted.txt is a **derived** rendering of the supplied
  original UTF-16 record: exactly two local absolute directory paths replaced with
  generic source/destination placeholders, encoding normalized to UTF-8. Numeric
  and artifact-result lines retained; it is not the unchanged original log.
- verification_summary.json is a new data-minimized aggregate based on the
  historical audit CSVs and validation log, direct count of fingerprint-array
  lengths, and comparison of the two supplied config copies. No case characteristics
  or identifiers included.
- historical_synthetic_tests.txt is a transcript of the four-test terminal
  screenshot supplied in chat, not a new local pytest log. The screenshot itself
  contains personal local machine paths and was not copied.
- Recomputed audit_comparison.csv and audit_comparison.md in a disposable copy;
  CSV table content and Markdown matched the original.
- Compiled all four source files; direct synthetic scanner check returned a
  detected case and path and a redacted path_example. This is not a full pytest
  run. No torch, pytest or nibabel in packaging environment; original full tests
  and model inference not repeated.
- Actual checkpoint lengths and cryptographic hashes unavailable; the unit
  conversion of rounded audit values was checked. The formal test result concerns
  one reference scan and no general anonymization guarantee.

## Deliberate exclusions

The raw dataset_fingerprint.json (1559 per-scan shapes and spacings), debug.json
(internal environment data), progress figure, config.json (local installation
metadata), CT and segmentation NIfTI files, configuration JSON copies, any model
weights, caches and raw unredacted logs are not included. They are unnecessary
for a data-minimized evidence package. Obtain the official inference files from
an authorized source during genuine reproduction. Original input files remain
unchanged outside this export. The retained code is internal review only; check
rights and staged file contents before committing.
