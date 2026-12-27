import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--scores", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--protocol", type=Path, required=True)
args = parser.parse_args()

selection = json.loads(args.selection.read_text())
protocol = json.loads(args.protocol.read_text())

selected = selection["selected_epoch"]
trigger = selection["stop_trigger_epoch"]
late_epoch = selection["comparison_epoch"]

expected_epochs = set(protocol["planned_mia_epochs"])
expected_epochs.add(selected)

if trigger is not None:
    expected_epochs.add(trigger)

assert expected_epochs.issubset(protocol["checkpoint_epochs"])


df = pd.read_csv(args.scores)

metrics = ["dice", "a1_loss", "a4_gradnorm"]

assert set(metrics + [
    "member", "image_id", "epoch"
]).issubset(df.columns)

assert len(df) == len(expected_epochs) * 92
assert not df.duplicated(
    ["member", "image_id", "epoch"]
).any()

assert set(df["epoch"]) == expected_epochs

assert set(df["member"]) == {0, 1}
assert np.isfinite(df[metrics].to_numpy()).all()

wide = df.pivot(
    index=["member", "image_id"],
    columns="epoch",
    values=metrics
)

assert not wide.isna().any().any()

members = wide.xs(1, level="member")
nonmembers = wide.xs(0, level="member")

assert len(members) == 51
assert len(nonmembers) == 41
assert set(members.index).isdisjoint(nonmembers.index)

rng = np.random.default_rng(20261117)

def auc(pos, neg):
    d = pos[:, None] - neg[None, :]
    return np.mean(d > 0) + 0.5 * np.mean(d == 0)

rows = []

def report(metric, early, late, a, b, samples):
    lo, hi = np.quantile(samples, [0.025, 0.975])

    row = {
        "metric": metric,
        "early_epoch": early,
        "late_epoch": late,
        "early_value": a,
        "late_value": b,
        "delta_late_minus_early": b - a,
        "ci_lo": lo,
        "ci_hi": hi,
        "bootstrap_reps": len(samples)
    }

    rows.append(row)

    print(
        f"{metric} | {early} vs {late} | "
        f"{a:.4f} -> {b:.4f} | "
        f"Delta={b-a:+.4f} "
        f"95% CI [{lo:+.4f}, {hi:+.4f}]"
    )

pairs = list(dict.fromkeys([
    (selected, late_epoch),
    (300, late_epoch)
]))

for early, late in pairs:
    if early == late:
        continue

    print(f"\n=== Epoch {early} vs {late} ===")

    for metric in ["a1_loss", "a4_gradnorm"]:
        p0 = members[(metric, early)].to_numpy()
        p1 = members[(metric, late)].to_numpy()
        n0 = nonmembers[(metric, early)].to_numpy()
        n1 = nonmembers[(metric, late)].to_numpy()

        boot = []

        for _ in range(3000):
            ip = rng.integers(0, len(p0), len(p0))
            ix = rng.integers(0, len(n0), len(n0))

            boot.append(
                auc(p1[ip], n1[ix]) -
                auc(p0[ip], n0[ix])
            )

        report(
            metric, early, late,
            auc(p0, n0), auc(p1, n1), boot
        )

    for group, data in [
        ("member", members),
        ("nonmember", nonmembers)
    ]:
        a = data[("dice", early)].to_numpy()
        b = data[("dice", late)].to_numpy()
        delta = b - a

        boot = []

        for _ in range(5000):
            ix = rng.integers(0, len(a), len(a))
            boot.append(delta[ix].mean())

        report(
            group + "_dice",
            early, late,
            a.mean(), b.mean(), boot
        )

with args.output.open("x") as f:
    pd.DataFrame(rows).to_csv(f, index=False)

print("\nPaired bootstrap: PASS")
print("Aggregate results saved:", args.output)
