# Issue C — shareable run reports

**Partial historical source; final implementation and tests to be supplied.**

The [historical suite](../tests/test_privacy_historical.py) includes `test_run_report_does_not_store_directory_paths`. It checks that full directory paths are absent but allows plain filenames. This is not sufficient to demonstrate the final report's three requirements (removal of input/output path and filename information and a disclosure warning / shareable mode).

Add the actual final run-report patch or original code link, final three tests, upstream revision, and before/after test evidence here. No replacement implementation or fabricated passing tests have been inserted.
