"""Phase 4 follow-up: build an allow-list ("minimal") release of an nnU-Net / TotalSegmentator
model and verify that it gives exactly the same segmentation as the original release.

Usage: run with the project venv. Without arguments it uses the defaults below (the released
total --fast model, output to data_training_privacy/minimal_release, verification on the
repository's example CT), so it also works with VS Code's "Run Python File" once the venv is
the selected interpreter. Takes about 3 minutes; progress is printed at every step.

    .venv/Scripts/python.exe -I "Project KUL 26-27/training_privacy/minimal_release.py"
    # or explicitly:
    ... minimal_release.py --src <released model folder> --dst <output folder> --verify_ct <ct.nii.gz>
    ... minimal_release.py --no_verify          # only build the minimal release (a few seconds)

1. Allow-list copy: only plans.json, dataset.json and fold_*/checkpoint_final.pth per trainer
   folder are copied. Everything else (debug.json, dataset_fingerprint.json, progress.png,
   training logs, validation/, checkpoint_best.pth, .DS_Store, ...) is dropped and listed.
2. Checkpoint stripping: only the keys nnU-Net reads for inference are kept
   (network_weights, init_args, trainer_name, inference_allowed_mirroring_axes). Optimizer
   state (momentum buffers), grad-scaler state, training curves/timestamps and the epoch
   counter are removed.
3. Verification (--verify_ct): runs TotalSegmentator twice, with the original and with the
   minimal release, each in its own temporary TotalSegmentator home folder whose config has
   usage statistics switched OFF (so nothing is sent to the developers' statistics server and
   the user's own ~/.totalsegmentator is not touched), and compares the outputs voxel by voxel.

The original checkpoint is loaded with torch.load(weights_only=False), as TotalSegmentator itself
does: only use this on checkpoints from a source you trust (here: the official release).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    sys.exit(f"This script needs the project venv (torch, numpy, nibabel, TotalSegmentator).\n"
             f"You are running: {sys.executable}\n"
             f"Use: TotalSegmentator/.venv/Scripts/python.exe, or select it in VS Code via "
             f"'Python: Select Interpreter'.")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                   # TotalSegmentator/
DEFAULT_SRC = Path.home() / ".totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj"
DEFAULT_DST = REPO.parent / "data_training_privacy" / "minimal_release"
DEFAULT_CT = REPO / "tests/reference_files/example_ct.nii.gz"

KEEP_FILES = {"plans.json", "dataset.json"}
KEEP_CHECKPOINT = "checkpoint_final.pth"
KEEP_KEYS = ["network_weights", "init_args", "trainer_name", "inference_allowed_mirroring_axes"]


def size_mb(p):
    return p.stat().st_size / 1e6


def log(msg):
    print(msg, flush=True)


def build_minimal_release(src, dst):
    log(f"[1/3] Building minimal release\n      from {src}\n      to   {dst}")
    if dst.exists():
        shutil.rmtree(dst)
    dropped, kept = [], []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        if f.name in KEEP_FILES and len(rel.parts) == 2:                # <trainer>/plans.json, dataset.json
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / rel)
            kept.append(str(rel))
        elif f.name == KEEP_CHECKPOINT and rel.parent.name.startswith("fold_"):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            log(f"      stripping {rel} ({size_mb(f):.0f} MB) ...")
            ck = torch.load(f, map_location="cpu", weights_only=False)
            removed = {k: type(v).__name__ for k, v in ck.items() if k not in KEEP_KEYS}
            torch.save({k: ck[k] for k in KEEP_KEYS if k in ck}, dst / rel)
            kept.append(f"{rel}  ({size_mb(f):.1f} MB -> {size_mb(dst / rel):.1f} MB; removed keys: "
                        f"{', '.join(removed) or 'none'})")
        else:
            dropped.append(f"{rel}  ({size_mb(f) * 1000:.1f} kB)")
    log("      KEPT (allow-list):")
    for k in kept:
        log("        " + k)
    log("      DROPPED (not needed to run the model):")
    for d in dropped:
        log("        " + d)
    # Check retained files before allowing the release.
    from scan_artifacts import iter_files, scan_file

    unsafe = []

    for rel, raw in iter_files(dst):
        finding = scan_file(rel, raw, n_cases=0)

        if (
            finding["case_ids"]
            or finding["abs_paths"]
            or finding["host_user"]
        ):
            unsafe.append(str(rel))

    if unsafe:
        shutil.rmtree(dst)
        raise ValueError(
            f"Release blocked: {len(unsafe)} retained files "
            "contain possible identifiers or internal paths"
        )


def find_totalseg():
    """TotalSegmentator executable belonging to the running Python (venv: next to python.exe;
    a normal Windows install: in Scripts/), else the project venv, else PATH."""
    name = "TotalSegmentator.exe" if os.name == "nt" else "TotalSegmentator"
    exe_dir = Path(sys.executable).parent
    for cand in (exe_dir / name, exe_dir / "Scripts" / name, REPO / ".venv" / "Scripts" / name,
                 REPO / ".venv" / "bin" / "TotalSegmentator"):
        if cand.exists():
            return cand
    found = shutil.which("TotalSegmentator")
    if found:
        return Path(found)
    sys.exit("TotalSegmentator executable not found. Run this script with the project venv "
             "(TotalSegmentator/.venv/Scripts/python.exe), or use --no_verify.")


def run_totalseg(model_dir, ct, out_file, home):
    """Run TotalSegmentator --fast with model_dir as its only weights, in an isolated home folder."""
    results = home / "nnunet" / "results"
    results.mkdir(parents=True)
    shutil.copytree(model_dir, results / model_dir.name)
    (home / "config.json").write_text(json.dumps({
        "totalseg_id": "local_verification",      # not a real installation ID
        "send_usage_stats": False,                # never contact the statistics server
        "prediction_counter": 0,
        "statistics_disclaimer_shown": True,
    }, indent=4))
    env = {**os.environ, "TOTALSEG_HOME_DIR": str(home)}
    cmd = [str(find_totalseg()), "-i", str(ct), "-o", str(out_file), "--fast", "--ml", "-d", "cpu", "--quiet"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise RuntimeError(f"TotalSegmentator failed for {model_dir}")
    return out_file


def verify(src, dst, ct):
    import nibabel as nib
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        log(f"[2/3] Segmenting {ct.name} with the ORIGINAL release (usage statistics off; ~1-2 min) ...")
        a = run_totalseg(src, ct, tmp / "seg_original.nii.gz", tmp / "home_original")
        log(f"[3/3] Segmenting {ct.name} with the MINIMAL release (usage statistics off; ~1-2 min) ...")
        b = run_totalseg(dst, ct, tmp / "seg_minimal.nii.gz", tmp / "home_minimal")
        sa, sb = np.asarray(nib.load(a).dataobj), np.asarray(nib.load(b).dataobj)
        diff = int((sa != sb).sum())
        print(f"\nVERIFICATION on {ct.name}: original release -> {len(np.unique(sa)) - 1} structures, "
              f"{int((sa > 0).sum())} labelled voxels; minimal release -> {len(np.unique(sb)) - 1} structures, "
              f"{int((sb > 0).sum())} labelled voxels")
        print(f"Voxels that differ: {diff} of {sa.size} -> "
              + ("IDENTICAL segmentation" if diff == 0 and sa.shape == sb.shape else "DIFFERENT"))
        if sa.shape != sb.shape or diff != 0:    
            raise AssertionError(        
                f"Minimal release changed the segmentation: "
                f"{diff} differing voxels"    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(DEFAULT_SRC), help="released model folder, e.g. .../Dataset297_...")
    p.add_argument("--dst", default=str(DEFAULT_DST), help="where to write the minimal release (Dataset folder name is kept)")
    p.add_argument("--verify_ct", default=str(DEFAULT_CT), help="CT (NIfTI) to compare original vs minimal release on")
    p.add_argument("--no_verify", action="store_true", help="only build the minimal release")
    args = p.parse_args()
    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve() / src.name
    if not src.exists():
        sys.exit(f"Released model not found: {src}\nRun TotalSegmentator --fast once to download it, or pass --src.")
    build_minimal_release(src, dst)
    if not args.no_verify:
        verify(src, dst, Path(args.verify_ct).resolve())
    log("Done.")


if __name__ == "__main__":
    main()
