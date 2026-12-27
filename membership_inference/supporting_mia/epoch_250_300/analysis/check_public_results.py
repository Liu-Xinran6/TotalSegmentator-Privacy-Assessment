#!/usr/bin/env python3
"""Check internal numerical consistency of public aggregate result CSVs.

This is NOT verification against the private CT scans, original weights or
per-scan scores. It checks only the values in the published CSVs.
"""
from pathlib import Path
import csv
import argparse


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b, tolerance=0.0011):
    return abs(float(a) - float(b)) <= tolerance


def check(root):
    data = root / "results"
    epochs = rows(data / "D1_validation_all_checkpoints.csv")
    results = rows(data / "D1_results_250_300.csv")
    attacks = rows(data / "D1_epoch300_all_attack_auc.csv")
    bootstrap = rows(data / "D1_paired_bootstrap_250_300.csv")
    stops = rows(data / "early_stopping_summary.csv")

    expected_splits = {"Split 1", "Split 2", "Split 3"}
    assert len(epochs) == 36
    assert len(results) == 6
    assert len(attacks) == 18
    assert len(bootstrap) == 11
    assert len(stops) == 3

    epoch_map = {(r["split"], int(r["epoch"])): r for r in epochs}
    result_map = {(r["split"], int(r["epoch"])): r for r in results}
    assert len(epoch_map) == 36 and len(result_map) == 6
    assert {k[0] for k in epoch_map} == expected_splits

    for split in expected_splits:
        assert {e for (s, e) in epoch_map if s == split} == set(range(25, 301, 25))
        for epoch in (250, 300):
            r = result_map[(split, epoch)]
            assert close(r["validation_mean_dice"], epoch_map[(split, epoch)]["validation_mean_dice"], 0.000051)
            assert 0 <= float(r["a1_loss_auc"]) <= 1
            assert 0 <= float(r["a4_negative_grad_norm_auc"]) <= 1
        for name in ("a1_loss_auc", "a4_negative_grad_norm_auc"):
            assert float(result_map[(split, 300)][name]) > float(result_map[(split, 250)][name])

    attack_names = {r["attack"] for r in attacks}
    assert len(attack_names) == 6
    for split in expected_splits:
        found = [r for r in attacks if r["split"] == split]
        assert len(found) == 6
        for r in found:
            assert int(r["epoch"]) == 300
            assert 0 <= float(r["auc"]) <= 1
        for name, col in (("A1 loss", "a1_loss_auc"),
                          ("A4 negative gradient norm", "a4_negative_grad_norm_auc")):
            actual = next(r for r in found if r["attack"] == name)
            assert close(actual["auc"], result_map[(split,300)][col], 1e-10)

    assert len({(r["split"],r["metric"]) for r in bootstrap}) == len(bootstrap)
    metric_cols = {"loss": "a1_loss_auc", "grad": "a4_negative_grad_norm_auc",
                   "test_dice": "mia_test_nonmember_mean_dice", "member_dice": "member_mean_dice"}
    for r in bootstrap:
        name = r["metric"]
        assert name in metric_cols
        split = r["split"]
        col = metric_cols[name]
        diff = float(result_map[(split, 300)][col]) - float(result_map[(split, 250)][col])
        assert close(diff, r["delta_300_minus_250"])
        assert int(r["resamples"]) in (3000, 5000)
        lo = float(r["bootstrap_95ci_lower"])
        hi = float(r["bootstrap_95ci_upper"])
        assert lo <= hi
        assert lo <= float(r["delta_300_minus_250"]) <= hi

    for r in stops:
        assert r["split"] in expected_splits
        assert int(r["selected_epoch"]) == int(r["max_epoch"]) == 300
        assert int(r["checkpoint_interval_epochs"]) == 25
        assert float(r["min_delta"]) == .005
        assert int(r["patience_checks"]) == 3
        assert r["triggered"].lower() == "false"

    print("Public aggregate consistency check: PASS")
    print("Validated: 36 checkpoint Dice rows, 6 E250/E300 rows, 18 E300 attack rows,")
    print("           11 paired-bootstrap summary rows, 3 early-stopping summary rows")
    print("This does not independently verify the original private HPC computations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    check(args.root)
