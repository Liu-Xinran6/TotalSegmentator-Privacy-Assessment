#!/usr/bin/env python3
"""Generate four paper-style charts using ONLY public aggregate CSVs.

Uses matplotlib and the standard csv reader; no private medical scans, model
checkpoints, or per-scan membership records are accessed.
"""
from pathlib import Path
import argparse
import csv


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(root, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = root / "results"
    validations = read_csv(data / "D1_validation_all_checkpoints.csv")
    pairs = read_csv(data / "D1_results_250_300.csv")
    splits = [f"Split {s}" for s in (1,2,3)]
    pair = {(r["split"],int(r["epoch"])): r for r in pairs}

    # Figure 1: full utility trajectories (36 public aggregate points).
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    for split in splits:
        records = sorted((r for r in validations if r["split"] == split),
                         key=lambda r: int(r["epoch"]))
        ax.plot([int(r["epoch"]) for r in records],
                [float(r["validation_mean_dice"]) for r in records],
                marker="o", linewidth=1.8, markersize=4, label=split)
    ax.set(xlabel="Training epoch", ylabel="Mean per-scan foreground macro Dice",
           title="Validation Dice across saved checkpoints")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "01_validation_dice.png", dpi=180)
    plt.close(fig)

    def bars(name, key, title):
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        x = list(range(len(splits)))
        width = .34
        for j, epoch in enumerate((250,300)):
            ys = [float(pair[(s,epoch)][key]) for s in splits]
            positions = [xi + (-width/2 if j == 0 else width/2) for xi in x]
            rects = ax.bar(positions, ys, width, label=f"Epoch {epoch}", alpha=.80 if j == 0 else 1)
            for rect, y in zip(rects,ys):
                ax.text(rect.get_x()+rect.get_width()/2,y+.008,f"{y:.3f}",
                        ha="center",va="bottom",fontsize=9)
        ax.set_xticks(x, splits)
        ax.set_ylabel("Membership inference ROC AUC (0.5 = chance)")
        ax.set_title(title)
        ax.set_ylim(0,1.07)
        ax.axhline(.5, linestyle="--", linewidth=1, alpha=.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out/name,dpi=180)
        plt.close(fig)

    bars("02_loss_mia_auc.png", "a1_loss_auc", "Loss-based membership inference AUC")
    bars("03_gradient_norm_mia_auc.png", "a4_negative_grad_norm_auc",
         "Negative-gradient-norm MIA AUC (white-box)")

    # Figure 4: utility vs attack distinguishability. Higher AUC = more exposure.
    fig,ax=plt.subplots(figsize=(8.0, 4.8))
    for split in splits:
        x250=float(pair[(split,250)]["mia_test_nonmember_mean_dice"])
        x300=float(pair[(split,300)]["mia_test_nonmember_mean_dice"])
        y250=float(pair[(split,250)]["a4_negative_grad_norm_auc"])
        y300=float(pair[(split,300)]["a4_negative_grad_norm_auc"])
        line,=ax.plot([x250,x300],[y250,y300],marker="o",linewidth=1.8,label=split)
        ax.annotate("",xy=(x300,y300),xytext=(x250,y250),
                    arrowprops={"arrowstyle":"->","color":line.get_color(),"lw":1.4})
        ax.annotate("250",(x250,y250),xytext=(-12,-12),textcoords="offset points",fontsize=8)
        ax.annotate("300",(x300,y300),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.set(xlabel="MIA-test non-member mean Dice (utility)",
           ylabel="Negative-gradient-norm MIA AUC (white-box)",
           title="Exploratory privacy–utility comparison: E250 → E300")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"04_privacy_utility.png",dpi=180)
    plt.close(fig)
    print(f"Generated 4 figures in: {out}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir",type=Path,default=Path(__file__).resolve().parents[1]/"figures")
    args=parser.parse_args()
    main(args.root,args.out_dir)
