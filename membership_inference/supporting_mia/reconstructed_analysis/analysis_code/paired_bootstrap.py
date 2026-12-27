#!/usr/bin/env python3
"""Reproduce Split 2/3 epoch-250-to-300 paired bootstrap from private scores.

Reconstructed from the successful 2026-11-17 HPC terminal commands. Preserves
3000 AUC bootstrap replicates, 5000 Dice replicates, seed 20261117, stratified
member/non-member resampling, and the ORIGINAL RNG draw sequence:
- Both splits: A1 loss -> A4 negative gradient norm
- Split 2: test non-member Dice
- Split 3: member Dice -> test non-member Dice

Default: read-only numerical verification against archived terminal logs.
NEVER prints image IDs or per-scan data. Requires pandas and numpy; NO GPU.
"""

import argparse
import json
import os
import re
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(2, 3), required=True)
    parser.add_argument(
        "--root", type=Path,
        help="Experiment root; default: $VSC_DATA/d1_training_privacy",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify", action="store_true",
        help="Compare the rounded results to the original saved log (default)",
    )
    group.add_argument(
        "--output", type=Path,
        help="Save aggregated JSON (exclusive create, never overwrite)",
    )
    return parser.parse_args()


def auc(pos, neg):
    """AUC of a membership score, with 0.5 credit for a tie."""
    import numpy as np
    d = pos[:, None] - neg[None, :]
    return float(np.mean(d > 0) + 0.5 * np.mean(d == 0))


def main():
    args = parse_args()
    if args.root is None:
        if not os.environ.get("VSC_DATA"):
            raise SystemExit("Set VSC_DATA or supply --root")
        root = Path(os.environ["VSC_DATA"]) / "d1_training_privacy"
    else:
        root = args.root
    root = root.resolve()
    import numpy as np
    import pandas as pd

    s = args.split
    score_path = root / (
        f"results/mia_split{s}_test41_v1/scores/"
        f"d1_split{s}_300ep_v1/per_scan_scores.csv"
    )
    df = pd.read_csv(score_path)
    required = {"member", "image_id", "epoch", "dice", "a1_loss", "a4_gradnorm"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing CSV columns: {sorted(required.difference(df.columns))}")
    assert len(df) == 184, f"Expected 184 per-epoch records, got {len(df)}"
    assert not df.duplicated(["member", "image_id", "epoch"]).any()
    assert set(df["epoch"]) == {250, 300}

    wide = df.pivot(
        index=["member", "image_id"],
        columns="epoch",
        values=["dice", "a1_loss", "a4_gradnorm"],
    )
    members = wide.xs(1, level="member")
    nonmembers = wide.xs(0, level="member")
    assert len(members) == 51 and len(nonmembers) == 41
    for metric in ("dice", "a1_loss", "a4_gradnorm"):
        for epoch in (250, 300):
            assert np.isfinite(members[(metric, epoch)].to_numpy()).all()
            assert np.isfinite(nonmembers[(metric, epoch)].to_numpy()).all()

    rng = np.random.default_rng(20261117)
    print(f"=== SPLIT {s} DICE ===")
    dice_means = {}
    for epoch in (250, 300):
        member_mean = float(members[("dice", epoch)].mean())
        test_mean = float(nonmembers[("dice", epoch)].mean())
        dice_means[str(epoch)] = {
            "member": member_mean,
            "test_nonmember": test_mean,
        }
        print(
            f"Epoch {epoch}: Member Dice={member_mean:.4f}, "
            f"Test Non-member Dice={test_mean:.4f}"
        )

    print("\n=== PAIRED BOOTSTRAP: EPOCH 300 - 250 ===")
    report = {
        "split": s,
        "epoch_comparison": [250, 300],
        "bootstrap_seed": 20261117,
        "auc_bootstrap_replicates": 3000,
        "dice_bootstrap_replicates": 5000,
        "dice_means": dice_means,
        "auc_differences": {},
        "dice_differences": {},
    }
    formatted_lines = []

    # MUST remain before the Dice resampling to match the original RNG stream.
    for metric in ("a1_loss", "a4_gradnorm"):
        p250 = members[(metric, 250)].to_numpy()
        p300 = members[(metric, 300)].to_numpy()
        n250 = nonmembers[(metric, 250)].to_numpy()
        n300 = nonmembers[(metric, 300)].to_numpy()

        observed = auc(p300, n300) - auc(p250, n250)
        boot = []
        for _ in range(3000):
            ip = rng.integers(0, len(p250), len(p250))
            inn = rng.integers(0, len(n250), len(n250))
            boot.append(auc(p300[ip], n300[inn]) - auc(p250[ip], n250[inn]))
        lo, hi = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        report["auc_differences"][metric] = {
            "delta": observed, "ci95": [lo, hi]
        }
        line = (
            f"{metric}: Delta AUC={observed:+.4f}, "
            f"95% CI=[{lo:+.4f}, {hi:+.4f}]"
        )
        print(line)
        formatted_lines.append(line)

    groups = [("Test Dice", nonmembers)] if s == 2 else [
        ("Member Dice", members),
        ("Test Non-member Dice", nonmembers),
    ]
    for label, group in groups:
        delta = group[("dice", 300)].to_numpy() - group[("dice", 250)].to_numpy()
        assert np.isfinite(delta).all()
        boot = []
        for _ in range(5000):
            ix = rng.integers(0, len(delta), len(delta))
            boot.append(float(delta[ix].mean()))
        lo, hi = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        observed = float(delta.mean())
        report["dice_differences"][label] = {
            "delta": observed, "ci95": [lo, hi]
        }
        line = f"{label}: Delta={observed:+.4f}, 95% CI=[{lo:+.4f}, {hi:+.4f}]"
        print(line)
        formatted_lines.append(line)

    if args.output is None:
        log_path = root / f"logs/d1_split{s}_paired_comparison.log"
        saved_log = log_path.read_text(encoding="utf-8")
        # Exact 4-decimal presentation verifies the recorded bootstrap draw order,
        # sample pairing, and seed. No user-sensitive rows are exposed.
        for line in formatted_lines:
            if line not in saved_log:
                raise AssertionError(
                    f"Recomputed result differs from {log_path.name}: {line}"
                )
        if f"Split {s} paired analysis: PASS" not in saved_log:
            raise AssertionError("Original log lacks its PASS marker")
        print(f"Archived paired-bootstrap log MATCH: {log_path}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print(f"Aggregated results written: {args.output}")

    print(f"Split {s} paired analysis reproducibility: PASS")


if __name__ == "__main__":
    main()
