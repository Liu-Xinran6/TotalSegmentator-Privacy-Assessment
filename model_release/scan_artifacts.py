"""Phase 4: scan a folder of nnU-Net files for information about patients and the training
environment.

Usage:
    python scan_artifacts.py <folder> --label <scenario> --out_dir <dir> [--n_cases 20]

Reads every file without executing anything: JSON/text as text, .pkl and the pickles inside
.pth checkpoints as raw opcodes (pickletools), NIfTI headers via nibabel, .zip archives by
recursing into them. For each file it reports:

    needed       is the file needed to run the model? (yes / optional / no)
    case_ids     TotalSegmentator subject IDs (sNNNN) in the file name or content
    host_user    this machine's hostname, user name or home path, or a 'hostname' field
    abs_paths    absolute file system paths
    timestamps   dates/times, or epoch timestamp fields
    per_case     one record per case (JSON lists with n_cases entries, per-case metrics)
    optimizer    optimizer state (momentum buffers) inside a checkpoint
    curves       training curves / logging
    patient_data image or segmentation content of a patient (arrays, NIfTI)

Examples in the output are masked (<hostname>, <user>, <home>, <case-id>), so the CSV can be
shared. Writes <out_dir>/audit_<label>.csv.
"""
import argparse
import getpass
import io
import json
import pickletools
import re
import socket
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

HOST = socket.gethostname()
USER = getpass.getuser()
HOME = str(Path.home())
CASE_RE = re.compile(r"(?<![A-Za-z0-9])s\d{4}(?![0-9])")
# Real paths only: a Unix root folder or a drive letter (not part of a word, so not "https:/"),
# followed by ordinary path characters (binary weight data decoded as text does not match).
PATH_RE = re.compile(r"(?:/(?:content|mnt|home|root|dojo|tmp|Users|data)/[\w.\-/]+"
                     r"|(?<![A-Za-z])[A-Za-z]:[\\/](?:[\w.\- ]+[\\/])*[\w.\-]+)")
DATE_RE = re.compile(r"20\d\d[-_]\d{1,2}[-_]\d{1,2}(?:[ _T]\d{1,2}[-_:]\d{1,2}(?:[-_:]\d{1,2})?)?")
ARRAY_EXT = (".npz", ".npy", ".b2nd", ".nii", ".nii.gz", ".nrrd", ".mha")


def mask(s):
    for v, m in ((HOST, "<hostname>"), (HOME, "<home>"), (USER, "<user>")):
        if v and len(v) > 2:
            s = s.replace(v, m)
    return CASE_RE.sub("<case-id>", s)


def needed(rel):
    name = rel.name
    if name in ("plans.json", "dataset.json") or (name == "checkpoint_final.pth" and rel.parent.name.startswith("fold_")):
        return "yes"
    if name == "checkpoint_best.pth":
        return "optional"
    return "no"


def pickle_strings(data):
    """Text strings stored in a pickle. Raw bytes (e.g. numpy scalars inside torch checkpoints) are
    pickled as a string followed by the encoding marker 'latin1'; those are skipped, as are
    BINSTRING opcodes, so binary number data cannot produce false matches."""
    events, memo, last = [], {}, None   # events: strings pushed, incl. memo references back to strings
    try:
        for op, arg, _ in pickletools.genops(data):
            if "UNICODE" in op.name and isinstance(arg, str):
                events.append(("new", arg))
                last = arg
                continue
            if op.name in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE") and last is not None:
                memo[arg if op.name != "MEMOIZE" else len(memo)] = last
            elif op.name in ("GET", "BINGET", "LONG_BINGET") and arg in memo:
                events.append(("ref", memo[arg]))
            last = None
    except Exception:
        pass
    out = []
    for i, (kind, s) in enumerate(events):
        if kind == "new" and s != "latin1" and not (i + 1 < len(events) and events[i + 1][1] == "latin1"):
            out.append(s)
    return out


def extract_text(path, raw):
    """Return (text, extra_flags) for a file's content."""
    name = path.name.lower()
    flags = set()
    if name.endswith((".json", ".txt", ".csv", ".log", ".md", ".yaml", ".yml", ".sh", ".py")):
        return raw.decode("utf-8", "ignore"), flags
    if name.endswith(".pkl"):
        return "\n".join(pickle_strings(raw)), flags
    if name.endswith(".pth") or name.endswith(".model"):
        strs = []
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for n in z.namelist():
                    if n.endswith(".pkl"):
                        strs += pickle_strings(z.read(n))
        except zipfile.BadZipFile:
            strs = pickle_strings(raw)
        text = "\n".join(strs)
        if "momentum_buffer" in strs or "optimizer_state" in strs:
            flags.add("optimizer")
        if any(k in strs for k in ("train_losses", "epoch_start_timestamps", "ema_fg_dice", "val_losses")):
            flags.add("curves")
        return text, flags
    if name.endswith((".nii", ".nii.gz")):
        flags.add("patient_data")
        try:
            import nibabel as nib
            with tempfile.NamedTemporaryFile(suffix=".nii.gz" if name.endswith(".gz") else ".nii", delete=False) as f:
                f.write(raw)
            h = nib.load(f.name).header
            Path(f.name).unlink()
            return " ".join(str(h[k]) for k in ("descrip", "aux_file", "intent_name", "db_name") if k in h), flags
        except Exception:
            return "", flags
    if name.endswith(ARRAY_EXT):
        flags.add("patient_data")
        return "", flags
    if name.endswith(".png"):
        if "progress" in name:
            flags.add("curves")
        return "", flags
    if len(raw) < 2_000_000:
        return raw.decode("utf-8", "ignore"), flags
    return "", flags


def per_case_records(path, text, n_cases):
    if not path.name.endswith(".json") or not n_cases:
        return ""
    try:
        obj = json.loads(text)
    except Exception:
        return ""
    hits = []

    def walk(o, key=""):
        if isinstance(o, list):
            if len(o) == n_cases and key:
                hits.append(key)
            for x in o[:3]:
                walk(x, key)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
    walk(obj)
    if path.name == "summary.json" and "metric_per_case" in text:
        hits.append("metric_per_case")
    return ", ".join(sorted(set(hits)))


def scan_file(rel, raw, n_cases):
    text, flags = extract_text(rel, raw)
    hay = str(rel) + "\n" + text
    cases = sorted(set(CASE_RE.findall(hay)))
    host_hits = [v for v, lab in ((HOST, "hostname"), (USER, "user"), (HOME, "home")) if v and len(v) > 2 and v in hay]
    if re.search(r'"hostname"|\bhostname\b', text):
        host_hits.append("hostname field")
    paths = sorted(set(PATH_RE.findall(text)))
    dates = DATE_RE.findall(hay)
    ts_fields = [k for k in ("epoch_start_timestamps", "epoch_end_timestamps") if k in text]
    return {
        "file": mask(str(rel).replace("\\", "/")),
        "size_kb": round(len(raw) / 1024, 1),
        "needed": needed(rel),
        "case_ids": len(cases),
        "host_user": ", ".join(sorted(set("hostname" if "hostname" in h or h == HOST else
                                          ("home" if h == HOME else "user") for h in host_hits))),
        "abs_paths": len(paths),
        "path_example": "<absolute-path>" if paths else "",
        "timestamps": len(dates) + len(ts_fields),
        "per_case": per_case_records(rel, text, n_cases),
        "optimizer": "yes" if "optimizer" in flags else "",
        "curves": "yes" if "curves" in flags else "",
        "patient_data": "yes" if "patient_data" in flags else "",
    }


def iter_files(root):
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root)
            raw = p.read_bytes()
            if p.suffix == ".zip":
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for n in z.namelist():
                        if not n.endswith("/"):
                            yield rel / n, z.read(n)
            else:
                yield rel, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--label", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_cases", type=int, default=0, help="number of training cases (detects per-case lists)")
    args = p.parse_args()

    rows = [scan_file(rel, raw, args.n_cases) for rel, raw in iter_files(Path(args.folder))]
    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"audit_{args.label}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.max_rows", 500)
    print(f"=== {args.label}: {len(df)} files ===")
    if len(df):
        flagged = df[(df.case_ids > 0) | (df.host_user != "") | (df.abs_paths > 0) | (df.per_case != "")
                     | (df.optimizer != "") | (df.patient_data != "")]
        print(f"{len(flagged)} files contain something sensitive; {int((flagged.needed == 'no').sum())} of them "
              f"are not needed to run the model.\n")
        print(df.drop(columns=["path_example"]).to_string(index=False))
    print(f"\nwrote {out / f'audit_{args.label}.csv'}")


if __name__ == "__main__":
    main()
