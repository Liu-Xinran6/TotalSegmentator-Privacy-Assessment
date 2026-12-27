# Issue A — telemetry

- [Original patch](issue_a_telemetry.patch): disabled by default; omit persistent installation ID, prediction counter, and license number from telemetry as applicable.
- [Focused four-test suite](test_issue_a_telemetry.py): both sending paths are checked through mocked HTTP requests.
- [Baseline/patched reproduction commands](../README.md).

This is the revised telemetry suite, not an additional four distinct tests on top of the historical suite. The patch does not guarantee network-level anonymity or alter the separate license-validation service. Original patch and test bytes retained; tests not rerun here.
