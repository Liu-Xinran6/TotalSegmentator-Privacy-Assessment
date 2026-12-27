"""Privacy test suite for TotalSegmentator (Group 38, Privacy and Big Data PIA).

These tests follow test-driven development (TDD) applied to privacy:

    1. Red:      each test states a privacy requirement. It FAILS as long as
                 TotalSegmentator does not meet that requirement.
    2. Green:    we implement our recommendation until the test passes.
    3. Refactor: we clean up the implementation while the test stays green.

A failing test is therefore not a bug in the test suite: it tells the developers
that a privacy issue is still open. A passing test tells them the issue is fixed.

Every test is linked to an issue from our threat model, to a LINDDUN threat
category and to a trust boundary in the architecture diagram (Figure 1):

    Trust boundary TB1: hospital environment  <->  external TotalSegmentator servers
                        (stats.totalsegmentator.com, backend.totalsegmentator.com)
    Trust boundary TB2: hospital environment  <->  external researchers receiving outputs

    Issue  Test                                                   LINDDUN                        Boundary
    -----  -----------------------------------------------------  -----------------------------  --------
    A      test_telemetry_is_disabled_by_default                  Unawareness, Non-compliance    TB1
    A      test_fresh_installation_sends_no_telemetry             Unawareness, Data disclosure   TB1
    A      test_telemetry_runs_are_not_linkable                   Linking                        TB1
    A      test_telemetry_does_not_send_license_number            Linking, Identifying           TB1
    B      test_dicom_seg_output_can_be_pseudonymised             Identifying, Data disclosure   TB2
    C      test_run_report_does_not_store_directory_paths         Identifying, Data disclosure   TB2
    D      test_dcm_to_nifti_deletes_extracted_dicom_files        Data disclosure,Non-compliance TB2

The tests are unit-level: they need no GPU, no model weights and no real patient
data. All network calls are intercepted, so running the suite never sends
anything to the TotalSegmentator servers. Patient data is synthetic.

Run with:  pytest "Project KUL 26-27/test_privacy.py" -v
"""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from totalsegmentator import config as config_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Synthetic patient identifiers. They must never appear in data shared across
# a trust boundary.
PATIENT_NAME = "Doe^Jane"
PATIENT_ID = "PAT-0042-SECRET"
PATIENT_BIRTH_DATE = "19800101"

# Minimal set of run parameters that python_api.totalsegmentator() passes to
# send_usage_stats() after a segmentation run.
RUN_PARAMS = {"task": "total", "fast": False, "preview": False, "multilabel": False,
              "roi_subset": None, "statistics": False, "radiomics": False}


@pytest.fixture
def fresh_install(tmp_path, monkeypatch):
    """Simulate a first-time installation by pointing the config dir to an empty folder.

    This guarantees the tests never read or modify the real ~/.totalsegmentator/config.json.
    """
    monkeypatch.setenv("TOTALSEG_HOME_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def captured_requests(monkeypatch):
    """Intercept every outgoing HTTP POST from the config module and record it instead of sending it.

    Each recorded entry is a dict {"url": ..., "json": ...}, i.e. exactly what would have
    crossed trust boundary TB1.
    """
    sent = []

    def fake_post(url, json=None, **kwargs):
        sent.append({"url": url, "json": json})

        class _Response:
            ok = True

            def json(self):
                return {"status": "ok"}

        return _Response()

    monkeypatch.setattr(config_module.requests, "post", fake_post)
    return sent


def _opt_in(config_dir, **extra):
    """Simulate a user who explicitly enabled telemetry (and optionally set other config keys)."""
    config_file = config_dir / "config.json"
    config = json.loads(config_file.read_text())
    config["send_usage_stats"] = True
    config.update(extra)
    config_file.write_text(json.dumps(config))
    return config


def _write_synthetic_ct_series(folder, n_slices=4, size=16):
    """Write a tiny synthetic axial CT series that carries the fake patient identifiers above."""
    import pydicom
    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    ct_image_storage = "1.2.840.10008.5.1.4.1.1.2"

    for i in range(n_slices):
        sop_uid = generate_uid()
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = ct_image_storage
        meta.MediaStorageSOPInstanceUID = sop_uid
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = pydicom.Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = ct_image_storage
        ds.SOPInstanceUID = sop_uid
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.Modality = "CT"
        ds.PatientName = PATIENT_NAME
        ds.PatientID = PATIENT_ID
        ds.PatientBirthDate = PATIENT_BIRTH_DATE
        ds.PatientSex = "F"
        ds.StudyDate = "20261015"
        ds.StudyTime = "120000"
        ds.StudyID = "1"
        ds.AccessionNumber = "ACC-0042"
        ds.ReferringPhysicianName = "Smith^John"
        ds.SeriesNumber = 1
        ds.InstanceNumber = i + 1
        ds.ImagePositionPatient = [0.0, 0.0, float(i)]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 1.0
        ds.Rows = size
        ds.Columns = size
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = 0
        ds.RescaleSlope = 1
        ds.PixelData = np.zeros((size, size), dtype=np.int16).tobytes()
        ds.save_as(str(folder / f"slice_{i:03d}.dcm"), enforce_file_format=True)


# ---------------------------------------------------------------------------
# Issue A: telemetry across trust boundary TB1
# ---------------------------------------------------------------------------

def test_telemetry_is_disabled_by_default(fresh_install):
    """Issue A | LINDDUN: Unawareness, Non-compliance | Trust boundary TB1

    Requirement: a new installation must not have usage statistics enabled. Sending
    statistics must be an explicit opt-in (GDPR Art. 25(2), data protection by default).

    Current behaviour: setup_totalseg() writes "send_usage_stats": true into the new
    config.json (totalsegmentator/config.py). Hospital staff are not asked, and the
    only way to turn it off is to edit a hidden config file.

    Passes when: the default config has send_usage_stats set to False.
    """
    config = config_module.setup_totalseg()

    assert config["send_usage_stats"] is False, (
        "Telemetry is enabled by default on a fresh installation; it should be opt-in."
    )


def test_fresh_installation_sends_no_telemetry(fresh_install, captured_requests):
    """Issue A | LINDDUN: Unawareness, Data disclosure | Trust boundary TB1

    Requirement: after a segmentation run on a fresh installation, no data at all
    may leave the hospital to the statistics server unless the user opted in.

    This checks the actual behaviour (an HTTP request is made), not only the config
    value, so it also catches a fix that changes the default but still sends data.

    Current behaviour: send_usage_stats() posts a run log to
    https://stats.totalsegmentator.com/log_totalseg_run after every run.

    Passes when: no request is captured.
    """
    config = config_module.setup_totalseg()

    config_module.send_usage_stats(config, dict(RUN_PARAMS))

    assert captured_requests == [], (
        f"A fresh installation sent {len(captured_requests)} telemetry request(s) "
        f"without consent: {[r['url'] for r in captured_requests]}"
    )


def test_telemetry_runs_are_not_linkable(fresh_install, captured_requests):
    """Issue A | LINDDUN: Linking | Trust boundary TB1

    Requirement: even when a user opts in to usage statistics, the statistics
    server must not be able to link separate runs to the same installation
    (data minimisation, GDPR Art. 5(1)(c)).

    Current behaviour: every request contains the same persistent "totalseg_id",
    generated once at installation and stored in config.json. Combined with the
    sender's IP address, the server can build a long-term profile of one hospital:
    how many scans it processes, which tasks (e.g. cardiac, brain) and when.

    Passes when: two runs do not share an installation identifier (it is removed,
    or replaced by a fresh random value per run).
    """
    config_module.setup_totalseg()
    config = _opt_in(fresh_install)

    config_module.send_usage_stats(config, dict(RUN_PARAMS))
    config_module.send_usage_stats(config, dict(RUN_PARAMS))

    assert len(captured_requests) == 2, "Expected one telemetry request per run after opting in."
    first_id = captured_requests[0]["json"].get("totalseg_id")
    second_id = captured_requests[1]["json"].get("totalseg_id")
    assert first_id is None or first_id != second_id, (
        f"Both runs were sent with the same persistent installation ID '{first_id}', "
        "so the statistics server can link them."
    )


def test_telemetry_does_not_send_license_number(fresh_install, captured_requests):
    """Issue A | LINDDUN: Linking, Identifying | Trust boundary TB1

    Requirement: usage statistics must not contain the license number.

    Current behaviour: send_usage_stats() reads the license number from config.json
    and adds it to every telemetry request. A license is issued to a registered
    person or institution, so this ties all usage data to a known identity.
    Licence validation is a separate request and does not need the statistics channel.

    Passes when: the telemetry payload carries no license number.
    """
    config_module.setup_totalseg()
    config = _opt_in(fresh_install, license_number="aca_12345678901234")

    config_module.send_usage_stats(config, dict(RUN_PARAMS))

    assert len(captured_requests) == 1, "Expected one telemetry request after opting in."
    payload = captured_requests[0]["json"]
    assert not payload.get("license_number"), (
        f"Telemetry request contains the license number '{payload.get('license_number')}'."
    )


# ---------------------------------------------------------------------------
# Issue B: identifiers in DICOM SEG output across trust boundary TB2
# ---------------------------------------------------------------------------

def test_dicom_seg_output_can_be_pseudonymised(tmp_path):
    """Issue B | LINDDUN: Identifying, Data disclosure | Trust boundary TB2

    Requirement: when segmentations are exported to share with external researchers,
    TotalSegmentator must be able to write a DICOM SEG file without the patient's
    direct identifiers (name, ID, birth date). Researchers need the anatomy, not the
    identity (GDPR Art. 5(1)(c) data minimisation, Art. 89(1) pseudonymisation).

    Clinical use inside the hospital still needs the identifiers to match the result
    to the patient in PACS, so this is an option (deidentify=True), not the default.

    Current behaviour: save_mask_as_dicomseg() (totalsegmentator/dicom_io.py) copies
    PatientName, PatientID and PatientBirthDate from the input scan into the output
    and has no option to remove them. Our 18 Oct draft confirmed this on real output.

    This test is in the TDD "the function does not exist yet" stage: it fails until
    the deidentify option is implemented.

    Passes when: save_mask_as_dicomseg(..., deidentify=True) writes a file in which
    none of the original identifiers appear.
    """
    pytest.importorskip("highdicom")
    import pydicom
    from totalsegmentator.dicom_io import save_mask_as_dicomseg

    if "deidentify" not in inspect.signature(save_mask_as_dicomseg).parameters:
        pytest.fail("save_mask_as_dicomseg() has no 'deidentify' option yet: "
                    "DICOM SEG output always carries the patient's identifiers.")

    dicom_dir = tmp_path / "ct_series"
    _write_synthetic_ct_series(dicom_dir)
    mask = np.zeros((16, 16, 4), dtype=np.uint8)
    mask[4:12, 4:12, 1:3] = 1  # a small "liver" segment
    output_file = tmp_path / "seg.dcm"

    save_mask_as_dicomseg(mask, {1: "liver"}, dicom_dir, output_file, np.eye(4),
                          deidentify=True)

    seg = pydicom.dcmread(str(output_file))
    assert str(seg.PatientName) != PATIENT_NAME, "PatientName was copied into the shared output."
    assert str(seg.PatientID) != PATIENT_ID, "PatientID was copied into the shared output."
    assert str(seg.get("PatientBirthDate", "")) != PATIENT_BIRTH_DATE, \
        "PatientBirthDate was copied into the shared output."


# ---------------------------------------------------------------------------
# Issue C: file paths in the run report across trust boundary TB2
# ---------------------------------------------------------------------------

def test_run_report_does_not_store_directory_paths(tmp_path):
    """Issue C | LINDDUN: Identifying, Data disclosure | Trust boundary TB2

    Requirement: the run report written with --report must not contain the full
    input and output paths, because hospitals often name folders after patients
    (e.g. /scans/Doe_Jane_19800101/ct.nii.gz). The report is a file meant for
    pipelines and is easily shared together with the segmentation results.

    Current behaviour: build_run_report() (totalsegmentator/python_api.py) stores
    str(input) and str(output), i.e. the complete paths.

    Passes when: the report contains no directory part of either path. Keeping the
    plain file name is allowed; that limitation is discussed in the report.
    """
    from totalsegmentator.python_api import build_run_report

    patient_folder = "Doe_Jane_19800101"
    input_path = tmp_path / "scans" / patient_folder / "ct.nii.gz"
    output_path = tmp_path / "results" / patient_folder / "seg"
    output_path.mkdir(parents=True)

    report = build_run_report(input_path, output_path, task="total", device="cpu",
                              fast=False, fastest=False, ml=False, output_type="nifti",
                              roi_subset=None, runtime_seconds=1.0)

    report_text = json.dumps(report)
    assert patient_folder not in report_text, (
        f"Run report reveals the patient folder name: input='{report['input']}', "
        f"output='{report['output']}'"
    )
    for field in ("input", "output"):
        assert Path(report[field]).name == report[field], (
            f"Run report field '{field}' contains a full path: {report[field]}"
        )

# ---------------------------------------------------------------------------
# Issue D: unzipped raw DICOM files left behind in temporary folder
# ---------------------------------------------------------------------------

def test_dcm_to_nifti_deletes_extracted_dicom_files(tmp_path):
    """Issue D | LINDDUN: Data disclosure, Non-compliance | Trust boundary TB2

    Requirement: when the input scan is a ZIP archive of DICOM slices,
    dcm_to_nifti() extracts the raw .dcm files (which carry the patient's name,
    ID and birth date) into a subfolder Only for the duration of the NIfTI
    conversion. Once the NIfTI file is written, the extracted raw DICOM files
    must be deleted immediately (GDPR Art. 5(1)(e) storage limitation and
    Art. 5(1)(f) integrity and confidentiality; see "Temp dir: DICOM unzipped"
    in Figure 1).

    Current behaviour: dcm_to_nifti() (totalsegmentator/dicom_io.py) extracts
    the zip archive into tmp_dir / "extracted_dcm" and converts it to NIfTI,
    but never deletes "extracted_dcm" afterwards. In tools or pipelines where
    a work directory is passed via tmp_dir or kept with --debug, the raw
    identifiable DICOM slices remain on disk permanently.

    Passes when: dcm_to_nifti() cleans up "extracted_dcm" in a finally block so
    no raw .dcm files with patient identifiers remain after conversion.
    """
    import zipfile
    import pydicom
    from totalsegmentator.dicom_io import dcm_to_nifti

    # 1. Create a synthetic DICOM series with fake patient identifiers and zip it
    raw_dicom_dir = tmp_path / "source_dicoms"
    _write_synthetic_ct_series(raw_dicom_dir)

    zip_input = tmp_path / "patient_scan.zip"
    with zipfile.ZipFile(zip_input, "w") as zf:
        for dcm_file in raw_dicom_dir.glob("*.dcm"):
            zf.write(dcm_file, arcname=dcm_file.name)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    nifti_output = work_dir / "converted.nii.gz"

    # 2. Run the DICOM-to-NIfTI conversion on the zip file
    dcm_to_nifti(zip_input, nifti_output, tmp_dir=work_dir)

    # 3. The converted NIfTI file should exist, but the raw unzipped DICOMs must be gone
    assert nifti_output.exists(), "Expected dcm_to_nifti() to produce a NIfTI file."

    extracted_dir = work_dir / "extracted_dcm"
    leftover_dicoms = list(extracted_dir.glob("*.dcm")) if extracted_dir.exists() else []
    if leftover_dicoms:
        leaked_ds = pydicom.dcmread(str(leftover_dicoms[0]))
        leaked_name = str(getattr(leaked_ds, "PatientName", ""))
    else:
        leaked_name = ""

    assert not extracted_dir.exists() and leftover_dicoms == [], (
        f"dcm_to_nifti() left {len(leftover_dicoms)} raw DICOM file(s) on disk in "
        f"'{extracted_dir}' still containing PatientName='{leaked_name}'."
    )


if __name__ == "__main__":
    # Allows running this file directly (e.g. the VS Code "Run Python File" button):
    # hands over to pytest, which collects and runs the tests above.
    raise SystemExit(pytest.main([__file__, "-v"]))
