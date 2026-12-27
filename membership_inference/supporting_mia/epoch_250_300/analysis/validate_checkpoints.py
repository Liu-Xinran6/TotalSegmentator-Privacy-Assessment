#!/usr/bin/env python3
"""Recompute and verify Split 2/3 validation Dice and early-stopping selection.

Reconstructed from the successful 2026-11-17 HPC terminal commands. This is
reusable source code, not a byte-for-byte record of the original inline input.

Default: read-only verification against existing HPC artifacts. Optional
--output-dir exports fresh copies, refusing to overwrite existing outputs.

Requires the original code_torch21/model_utils.py and a CUDA-enabled PyTorch
runtime (nnU-Net/2.4.2-foss-2023a-CUDA-12.1.1 on KU Leuven wICE).
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(2, 3), required=True)
    parser.add_argument(
        "--root", type=Path,
        help="Experiment root; default: $VSC_DATA/d1_training_privacy",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify", action="store_true",
        help="Read-only; compare recomputation to archived CSV/JSON (default)",
    )
    group.add_argument(
        "--output-dir", type=Path,
        help="Write recomputed CSV/JSON here; NEVER overwrite existing files",
    )
    parser.add_argument(
        "--tolerance", type=float, default=1e-4,
        help="Max absolute Dice difference allowed for verification (default 0.0001)",
    )
    return parser.parse_args()


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def calculate_selection(records, rule):
    """Preserve the original implementation's strictly greater comparison."""
    best_epoch = None
    best_score = -float("inf")
    bad_checks = 0
    trigger = None
    for epoch, score in records:
        if score > best_score + rule["min_delta"]:
            best_epoch, best_score, bad_checks = epoch, score, 0
        else:
            bad_checks += 1
        if bad_checks >= rule["patience_checks"]:
            trigger = epoch
            break
    return best_epoch, best_score, trigger


def verify_archive(root, split_number, records, selection, tol):
    archived = root / f"results/validation_split{split_number}_300ep_v1"
    csv_path = archived / "validation_dice.csv"
    json_path = archived / "early_stopping_selection.json"

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(records):
        raise AssertionError(
            f"Archived validation rows: {len(rows)}, recomputed: {len(records)}"
        )
    for saved, (epoch, score) in zip(rows, records):
        if int(saved["epoch"]) != epoch:
            raise AssertionError("Checkpoint epoch mismatch in saved CSV")
        saved_dice = float(saved["validation_mean_dice"])
        if abs(saved_dice - score) > tol:
            raise AssertionError(
                f"Epoch {epoch} Dice differs: saved={saved_dice:.8f}, "
                f"recomputed={score:.8f} (tolerance={tol})"
            )
    prior = read_json(json_path)
    for key in ("selected_epoch", "stop_trigger_epoch", "comparison_epoch"):
        if prior.get(key) != selection[key]:
            raise AssertionError(
                f"Early-stopping {key} differs: saved={prior.get(key)!r}, "
                f"recomputed={selection[key]!r}"
            )
    if abs(float(prior["selected_validation_dice"]) - selection["selected_validation_dice"]) > tol:
        raise AssertionError("Selected checkpoint Dice does not match archived result")
    print(f"Split {split_number}: archived validation CSV and selection JSON MATCH")
    print(f"Maximum allowed absolute Dice tolerance: {tol}")


def export_new(directory, records, selection):
    csv_path = directory / "validation_dice.csv"
    json_path = directory / "early_stopping_selection.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError("Destination file already exists; refusing overwrite")
    directory.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: protect original experimental artifacts.
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "validation_mean_dice"])
        writer.writerows(records)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
        handle.write("\n")
    print(f"Fresh derived files written in: {directory}")


def main():
    args = get_args()
    if args.root is None:
        if not os.environ.get("VSC_DATA"):
            raise SystemExit("Set VSC_DATA or supply --root")
        root = Path(os.environ["VSC_DATA"]) / "d1_training_privacy"
    else:
        root = args.root
    root = root.resolve()
    if args.tolerance < 0:
        raise SystemExit("--tolerance must be nonnegative")

    # The original helper module is in the adjacent project code, not in this
    # script's directory. Importing this way works from any current directory.
    sys.path.insert(0, str(root / "code_torch21"))
    import numpy as np
    import torch
    from model_utils import build_network, dice_per_class, normalise, predict_logits

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable; request a wICE GPU node first")

    s = args.split
    source = root / f"bundle/splits/split_{s}.json"
    protocol = read_json(root / f"protocol_split{s}_v1/protocol.json")
    split = read_json(source)
    run = root / f"results/d1_split{s}_300ep_v1"
    trained = read_json(run / "trained_on.json")
    data_dir = root / "bundle/preprocessed"

    val_ids = protocol["validation_ids"]
    test_ids = protocol["mia_test_nonmember_ids"]
    epochs = protocol["checkpoint_epochs"]
    rule = protocol["early_stop_rule"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == protocol["source_sha256"]
    assert set(trained["members"]) == set(split["members"])
    assert len(trained["members"]) == 51
    assert len(val_ids) == 10 and len(test_ids) == 41
    assert len(set(val_ids)) == 10 and len(set(test_ids)) == 41
    assert set(val_ids).isdisjoint(test_ids)
    assert set(val_ids + test_ids) == set(split["non_members"])
    assert set(val_ids).isdisjoint(trained["members"])
    assert epochs == list(range(25, 301, 25))
    assert rule["min_delta"] == 0.005 and rule["patience_checks"] == 3
    for epoch in epochs:
        checkpoint = run / f"checkpoint_ep{epoch:04d}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    records = []
    for epoch in epochs:
        checkpoint = run / f"checkpoint_ep{epoch:04d}.pth"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = ck["network_weights"]
        n_classes = weights["decoder.seg_layers.0.weight"].shape[0]
        net = build_network(n_classes, ck["init_args"]["features"])
        net.load_state_dict(weights)
        net.cuda().eval()
        stats = ck["init_args"]["norm_stats"]
        patch = ck["init_args"]["patch"]
        values = []
        with torch.no_grad():
            for image_id in val_ids:
                with np.load(data_dir / f"{image_id}.npz", allow_pickle=False) as z:
                    ct, label = z["ct"], z["label"]
                logits = predict_logits(net, normalise(ct, stats), patch, "cuda")
                pred = logits.argmax(0).numpy()
                d = dice_per_class(pred, label, n_classes)
                if not np.isfinite(d).any():
                    raise RuntimeError(f"No finite class Dice at epoch {epoch}")
                values.append(float(np.nanmean(d)))
        score = float(np.mean(values))
        assert np.isfinite(score)
        records.append((epoch, score))
        print(f"Epoch {epoch:3d}: Validation Dice = {score:.4f}", flush=True)
        del net, ck

    best_epoch, best_score, trigger = calculate_selection(records, rule)
    selection = {
        "selected_epoch": best_epoch,
        "selected_validation_dice": best_score,
        "stop_trigger_epoch": trigger,
        "comparison_epoch": 300,
    }
    # Split 3's original inline script also recorded these two parameter keys.
    if s == 3:
        selection["min_delta"] = rule["min_delta"]
        selection["patience_checks"] = rule["patience_checks"]

    print(f"Selected checkpoint: {best_epoch}")
    print(f"Patience triggered at: {trigger}")
    if args.output_dir:
        export_new(args.output_dir, records, selection)
    else:
        verify_archive(root, s, records, selection, args.tolerance)
    print(f"Split {s} validation reproducibility: PASS")


if __name__ == "__main__":
    main()
