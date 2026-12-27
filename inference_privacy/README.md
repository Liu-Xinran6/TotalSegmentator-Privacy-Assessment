# Inference-stage privacy safeguards — report Section 3

The supplied files are patch-based changes to upstream TotalSegmentator, not a complete fork. Test files use synthetic DICOM inputs, temporary files and intercepted HTTP POSTs. Do not combine old and revised telemetry tests when counting distinct requirements.

| Issue | Supplied artifacts | Final report alignment |
|---|---|---|
| A | [Telemetry patch and focused tests](telemetry/) | Four focused regression tests |
| B1 / B2 | [DICOM patch](dicom/) and two tests in the [historical suite](tests/test_privacy_historical.py) | Optional deidentification and extracted DICOM cleanup |
| C | [Historical run-report test](run_reports/) | Only one older path-removal test, which permits basenames; final three tests and fix missing |

The [historical seven-test suite](tests/test_privacy_historical.py) is preserved unchanged. It contains four earlier telemetry tests, two DICOM tests and one run-report test. The historical temporary-file test has Issue D in its docstring, corresponding to B2 in the final report. The focused telemetry suite supersedes the older four tests and also covers application-level telemetry, counters, and license removal.

## Set up an upstream checkout

The exact baseline commit for these two patches was not supplied. Ask the original contributor for the commit/branch; the blob IDs in the patch headers can help identify it. Do not apply to a different version and represent its outcomes as the original experiment. Use a disposable checkout, not a hospital production installation.

Example (POSIX shell, substitute paths and the confirmed commit):

```bash
PIA=/absolute/path/to/TotalSegmentator-Privacy-Assessment
git clone https://github.com/wasserth/TotalSegmentator.git totalseg-repro
cd totalseg-repro
git checkout BASE_COMMIT_FROM_TEAM
git hash-object totalsegmentator/config.py
git hash-object totalsegmentator/dicom_io.py
# Expected pre-image blob prefixes in the supplied patches: 93b4b20 and f129365.
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install pytest highdicom pydicom
```

Record the actually installed versions; the original inference environment is not pinned in the supplied files. On Windows activate the virtual environment using the appropriate PowerShell activation script. Verify the import resolves to this checkout before running tests:

```bash
python -c "import totalsegmentator; print(totalsegmentator.__file__)"
```

## Baseline and mitigated tests

From the same upstream checkout, before applying the patches:

```bash
python -m pytest "$PIA/inference_privacy/telemetry/test_issue_a_telemetry.py" -v
python -m pytest "$PIA/inference_privacy/tests/test_privacy_historical.py" -k 'dicom_seg or dcm_to_nifti' -v
```

Record the baseline results, not just exit status. These tests are expected to fail on the vulnerable implementation; a collection error, dependency failure or skipped test does not count as a demonstrated privacy regression failure.

Then apply the original patches only if the checks succeed. The DICOM patch has an inconsistent final hunk line count (6/22 declared; 5/21 supplied). Its original bytes are preserved; use Git's `--recount` option and check against the actual upstream pre-image before applying.

```bash
git apply --check "$PIA/inference_privacy/telemetry/issue_a_telemetry.patch"
git apply --recount --check "$PIA/inference_privacy/dicom/issue_b_dicom.patch"
git apply "$PIA/inference_privacy/telemetry/issue_a_telemetry.patch"
git apply --recount "$PIA/inference_privacy/dicom/issue_b_dicom.patch"
python -m pytest "$PIA/inference_privacy/telemetry/test_issue_a_telemetry.py" -v
python -m pytest "$PIA/inference_privacy/tests/test_privacy_historical.py" -k 'dicom_seg or dcm_to_nifti' -v
```

The proposed fixes should satisfy the six supplied A/B requirements. The patch-based application, imports and before/after tests were not run against the original upstream checkout in this packaging session. The DICOM SEG test may skip if highdicom is absent; install it and verify results. The C test is historical only; see [run reports](run_reports/). Do not report this as a fresh nine-test pass. Tests are not a full anonymization guarantee.

Review potential test output before committing, since errors may include local filesystem paths. Do not run these tests with identifiable data.
