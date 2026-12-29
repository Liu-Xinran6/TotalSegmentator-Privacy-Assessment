"""Explore what TotalSegmentator puts in a run report (PIA Issue C).

Run this file in PyCharm. It uses invented paths, needs no scan or AI model,
and makes no network request. This is an investigation script, separate from
the group's automated privacy requirement in test_privacy.py.
"""

import ast
import inspect
import json
import shutil
import sys
import tempfile
from pathlib import Path

# This file belongs in "Project KUL 26-27". Its parent is the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from totalsegmentator.python_api import build_run_report, totalsegmentator


FAKE_NAME = "Patient_Ada_Example"
FAKE_CASE_ID = "FAKE-CASE-0042"


def make_report(input_path, output_path):
    """Call the same report builder used after a TotalSegmentator run."""
    return build_run_report(
        input=Path(input_path),
        output=Path(output_path),
        task="total",
        device="cpu",
        fast=False,
        fastest=False,
        ml=False,
        output_type="nifti",
        roi_subset=None,
        runtime_seconds=1.23,
    )


def show_case(number, description, input_path, output_path):
    report = make_report(input_path, output_path)
    print(f"\nCHECK {number}: {description}")
    print("Report input:", report["input"])
    print("Report output:", report["output"])
    print("Fake patient name visible in report:", FAKE_NAME in json.dumps(report))
    return report


def report_cli_help():
    """Read only the --report help text from the CLI source code."""
    source_file = (
        Path(__file__).resolve().parents[1]
        / "totalsegmentator"
        / "bin"
        / "TotalSegmentator.py"
    )
    tree = ast.parse(source_file.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument":
            continue

        options = [
            arg.value for arg in node.args if isinstance(arg, ast.Constant)
        ]
        if "--report" in options:
            help_argument = next(
                (kw.value for kw in node.keywords if kw.arg == "help"),
                None,
            )
            return ast.literal_eval(help_argument) if help_argument is not None else ""

    raise RuntimeError("Could not find the --report command-line help text")


def main():
    print("RUN REPORT INVESTIGATION — all patient details below are invented")
    print("These path checks use the ordinary internal report; the shareable mode is tested in mitigation_anastasia.py.")

    # Check whether a patient-named INPUT folder appears in the report.
    first_report = show_case(
        1,
        "Patient name in input folder",
        "C:/hospital/scans/Patient_Ada_Example/ct.nii.gz",
        "C:/hospital/results/segmentation",
    )

    # Check whether a patient-named OUTPUT folder appears in the report.
    show_case(
        2,
        "Patient name in output folder",
        "C:/hospital/scans/ct.nii.gz",
        "C:/hospital/results/Patient_Ada_Example/segmentation",
    )

    # A folder-only fix would miss patient names placed in file names.
    show_case(
        3,
        "Patient name in input filename",
        "C:/hospital/scans/Patient_Ada_Example_ct.nii.gz",
        "C:/hospital/results/segmentation",
    )

    # Simulate a hospital copying a report to a researcher, entirely locally.
    with tempfile.TemporaryDirectory(prefix="pia_run_report_") as temporary:
        folder = Path(temporary)
        hospital_report = folder / "hospital" / "run_report.json"
        researcher_report = folder / "researcher" / "run_report.json"
        hospital_report.parent.mkdir()
        researcher_report.parent.mkdir()

        hospital_report.write_text(
            json.dumps(first_report, indent=2),
            encoding="utf-8",
        )
        shutil.copyfile(hospital_report, researcher_report)
        received = json.loads(
            researcher_report.read_text(encoding="utf-8")
        )

        print("\nCHECK 4: Local sharing simulation")
        print(
            "Fake patient name visible in researcher's copy:",
            FAKE_NAME in json.dumps(received),
        )
        print("Automatic sharing by TotalSegmentator: not tested or claimed")
        print("Network upload performed: no")

    # Inspect whether a report is created by default, without running the model.
    report_default = inspect.signature(totalsegmentator).parameters["report"].default
    report_guard = "if report is not None:" in inspect.getsource(totalsegmentator)

    print("\nCHECK 5: Is the run report optional?")
    print("Default value of report option:", report_default)
    print("Code writes report only when requested:", report_guard)

    # Check a different report field: output_files lists names of output files.
    with tempfile.TemporaryDirectory(prefix="pia_report_files_") as temporary:
        output_dir = Path(temporary) / "neutral_results"
        output_dir.mkdir()

        fake_output = output_dir / f"{FAKE_NAME}_liver.nii.gz"
        fake_output.touch()  # Empty placeholder; no real segmentation is needed.

        report = make_report("C:/hospital/scans/ct.nii.gz", output_dir)

        print("\nCHECK 6: Can output_files contain a patient name?")
        print("Fake name in input field:", FAKE_NAME in report["input"])
        print("Fake name in output field:", FAKE_NAME in report["output"])
        print("Report output_files:", report["output_files"])
        print(
            "Fake name in output_files:",
            any(FAKE_NAME in name for name in report["output_files"]),
        )
        print("This example uses a deliberately named placeholder file.")

    # Two reports can be linked through a repeated case code, even without a name.
    first = make_report(
        f"C:/hospital/scans/{FAKE_CASE_ID}/scan_1.nii.gz",
        "C:/hospital/results/run_1",
    )
    second = make_report(
        f"C:/hospital/scans/{FAKE_CASE_ID}/scan_2.nii.gz",
        "C:/hospital/results/run_2",
    )

    print("\nCHECK 7: Can two reports be linked by a repeated case code?")
    print("Fake case code in first report:", FAKE_CASE_ID in json.dumps(first))
    print("Same fake case code in second report:", FAKE_CASE_ID in json.dumps(second))
    print("A recipient with both reports could associate these two runs.")

    # A path can reveal internal folder names even when it has no patient name.
    internal = make_report(
        "C:/FictionalHospital/Oncology/private_scans/ct.nii.gz",
        "C:/FictionalHospital/results/segmentation",
    )

    print("\nCHECK 8: Can a report reveal internal hospital folder names?")
    print("Report input:", internal["input"])
    print("Fictional department visible:", "Oncology" in json.dumps(internal))
    print(
        "Fictional hospital folder visible:",
        "FictionalHospital" in json.dumps(internal),
    )

    # Check the wording of the --report CLI help, not all documentation.
    help_text = report_cli_help()
    warning_terms = (
        "patient",
        "sensitive",
        "identifier",
        "full input",
        "full output",
    )
    mentions_path_privacy = any(
        term in help_text.lower() for term in warning_terms
    )

    print("\nCHECK 9: Does --report help warn about patient-bearing paths?")
    print("CLI help text:", help_text)
    print("Patient/path privacy warning in that help text:", mentions_path_privacy)
    print("This checks the CLI help only; it does not measure user awareness.")


if __name__ == "__main__":
    main()
