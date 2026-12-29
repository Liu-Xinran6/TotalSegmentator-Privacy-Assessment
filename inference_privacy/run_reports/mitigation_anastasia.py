"""Automated privacy tests for a shareable TotalSegmentator run report.

C1: omit input and output paths from the shareable report.
C2: omit output filenames, which can also contain patient information.
C3: warn users in the --report command-line help.

Run this file in PyCharm. All names and files are synthetic. No model or
network access is required. The tests are expected to fail before mitigation.
"""

import ast
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from totalsegmentator.python_api import build_run_report


FAKE_PATIENT = "Patient_Ada_Example"


def make_report(input_path, output_path, *, shareable):
    if "shareable" not in inspect.signature(build_run_report).parameters:
        raise AssertionError("C1/C2 mitigation is missing: no shareable report mode")
    return build_run_report(
        input=input_path,
        output=output_path,
        task="total",
        device="cpu",
        fast=False,
        fastest=False,
        ml=False,
        output_type="nifti",
        roi_subset=None,
        runtime_seconds=1.23,
        shareable=shareable,
    )


def report_help_text():
    """Read the --report help string from the CLI without running the model."""
    path = REPO / "totalsegmentator" / "bin" / "TotalSegmentator.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr != "add_argument":
                continue
            options = [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
            if "--report" in options:
                help_argument = next((kw.value for kw in node.keywords if kw.arg == "help"), None)
                return ast.literal_eval(help_argument) if help_argument is not None else ""
    raise AssertionError("Could not find the --report command-line help")


class RunReportMitigationTests(unittest.TestCase):
    def test_c1_shareable_report_omits_input_and_output_paths(self):
        report = make_report(
            Path(f"C:/hospital/scans/{FAKE_PATIENT}/ct.nii.gz"),
            Path(f"C:/hospital/results/{FAKE_PATIENT}/segmentation"),
            shareable=True,
        )
        self.assertNotIn(FAKE_PATIENT, json.dumps(report))
        self.assertNotIn("C:/hospital", json.dumps(report).replace("\\\\", "/"))
        self.assertNotIn("hospital", str(report["input"]).lower())
        self.assertNotIn("hospital", str(report["output"]).lower())

    def test_c2_shareable_report_omits_output_filenames(self):
        with tempfile.TemporaryDirectory(prefix="pia_shareable_report_") as temporary:
            output_dir = Path(temporary) / "results"
            output_dir.mkdir()
            (output_dir / f"{FAKE_PATIENT}_liver.nii.gz").touch()
            report = make_report(
                Path("C:/hospital/scans/ct.nii.gz"), output_dir, shareable=True,
            )
            self.assertEqual(report["output_files"], [])
            self.assertNotIn(FAKE_PATIENT, json.dumps(report))

    def test_c3_report_help_warns_about_paths(self):
        help_text = report_help_text().lower()
        self.assertIn("patient", help_text)
        self.assertIn("path", help_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
