# Issue B — DICOM metadata and temporary storage

- [Original patch](issue_b_dicom.patch): adds the optional `deidentify` parameter to the DICOM SEG writer and cleanup of extracted DICOM files after conversion.
- [Original synthetic tests](../tests/test_privacy_historical.py): select `test_dicom_seg_output_can_be_pseudonymised` and `test_dcm_to_nifti_deletes_extracted_dicom_files`.
- [Reproduction commands](../README.md).

The selected tags are tested; the patch is not a complete DICOM deidentification procedure. The supplied patch changes the writer and conversion code; end-to-end CLI exposure and error-path cleanup are not independently established. In particular cleanup uses `ignore_errors=True`, so it is not fail-closed. The original patch has an inconsistent final hunk line count. Use `git apply --recount --check` as documented in the parent README; patch statistics parse with recount, but application to the actual base still requires verification. No fresh before/after result was obtained during packaging.
