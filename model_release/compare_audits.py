"""Phase 4: compare the audits of the shippable results folder across release scenarios.

Usage:
    python compare_audits.py --out_dir <dir> --labels results_full,after_cleanup,nnunet_export,real_release

File paths are normalised (dataset / trainer folder, case IDs, log timestamps), so the same
kind of file lines up across scenarios. Writes <out_dir>/audit_comparison.csv and .md.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

FINDINGS = ["case_ids", "host_user", "abs_paths", "timestamps", "per_case", "optimizer", "curves", "patient_data"]


def kind(path):
    p = re.sub(r"^.*Dataset\d{3}_[^/]*/", "", path)               # drop everything up to the (last) dataset folder
    p = re.sub(r"^[^/]*__[^/]*__[^/]*/", "<trainer>/", p)          # trainer__plans__config folder
    p = re.sub(r"training_log_[\d_]+\.txt", "training_log_<time>.txt", p)
    p = re.sub(r"<case-id>(_\d{4})?(_seg)?\.(nii\.gz|npz|pkl|b2nd|npy)", "<case>\\2.\\3", p)
    p = re.sub(r"fold_\d", "fold_N", p)
    return p


def describe(g):
    parts = []
    r = g.iloc[0]
    if (g.case_ids > 0).any():
        parts.append("case IDs")
    hu = ", ".join(sorted({x for v in g.host_user.fillna("") for x in str(v).split(", ") if x}))
    if hu:
        parts.append(hu)
    if (g.abs_paths > 0).any():
        parts.append("paths")
    if (g.timestamps > 0).any():
        parts.append("timestamps")
    if g.per_case.fillna("").ne("").any():
        parts.append("per-case records")
    if g.optimizer.fillna("").ne("").any():
        parts.append("optimizer state")
    if g.curves.fillna("").ne("").any():
        parts.append("training curves")
    if g.patient_data.fillna("").ne("").any():
        parts.append("patient image data")
    n = f" (x{len(g)})" if len(g) > 1 else ""
    return ("present" + n + (": " + "; ".join(parts) if parts else "")), r.needed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--labels", required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    labels = args.labels.split(",")

    table, needed = {}, {}
    for lab in labels:
        f = out / f"audit_{lab}.csv"
        if not f.exists():
            print(f"missing {f}, skipped")
            continue
        df = pd.read_csv(f, keep_default_na=False)
        df["kind"] = df.file.map(kind)
        for k, g in df.groupby("kind"):
            for c in ["case_ids", "abs_paths", "timestamps"]:
                g[c] = pd.to_numeric(g[c], errors="coerce").fillna(0)
            desc, nd = describe(g)
            table.setdefault(k, {})[lab] = desc
            needed[k] = nd
    comp = pd.DataFrame(table).T.reindex(columns=[l for l in labels if (out / f"audit_{l}.csv").exists()]).fillna("—")
    comp.insert(0, "needed to run model", pd.Series(needed))
    comp = comp.sort_index()
    comp.index.name = "file"
    comp.to_csv(out / "audit_comparison.csv")
    md = ["| " + " | ".join(["file"] + list(comp.columns)) + " |",
          "|" + "---|" * (len(comp.columns) + 1)]
    for k, r in comp.iterrows():
        md.append("| " + " | ".join([f"`{k}`"] + [str(v) for v in r.values]) + " |")
    (out / "audit_comparison.md").write_text("\n".join(md), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(comp.to_string())
    print(f"\nwrote {out / 'audit_comparison.csv'} and .md")


if __name__ == "__main__":
    main()
