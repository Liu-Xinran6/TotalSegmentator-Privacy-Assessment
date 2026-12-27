"""Verify the supplied historical source bytes after relocation and parse Python files.
No imports of training code, patient data, downloads or model execution are required.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    mapping = json.loads((ROOT / "provenance/ORIGINAL_PATH_MAP.json").read_text())
    lines = (ROOT / "provenance/ORIGINAL_PACKAGE_SHA256.txt").read_text().splitlines()
    errors = []
    count = 0
    for line in lines:
        if not line.strip():
            continue
        expected, old = line.split(maxsplit=1)
        p = ROOT / mapping[old.lstrip("*")]
        count += 1
        if not p.is_file() or sha256(p) != expected:
            errors.append(str(p.relative_to(ROOT)))
    print(f"Historical checksum entries verified: {count - len(errors)}/{count}")
    py_files = sorted(ROOT.rglob("*.py"))
    for p in py_files:
        if any(part in {".git", ".venv", "venv", "__pycache__"} for part in p.parts):
            continue
        try:
            ast.parse(p.read_bytes(), filename=str(p.relative_to(ROOT)))
        except (SyntaxError, UnicodeError) as e:
            errors.append(f"{p.relative_to(ROOT)}: {e}")
    print(f"Python source files inspected: {len(py_files)}")
    if errors:
        print("Changed/missing source or syntax issues:", *errors, sep="\n")
        return 1
    print("Snapshot integrity and Python syntax: PASS (not an experiment rerun)")
    return 0
if __name__ == "__main__":
    sys.exit(main())
