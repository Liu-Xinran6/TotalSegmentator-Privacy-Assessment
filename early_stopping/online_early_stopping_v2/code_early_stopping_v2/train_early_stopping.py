"""Phase 1: train a small TotalSegmentator-style model on the MEMBERS of one split.

Runs on CPU (laptop) or CUDA (Colab) with the same code. Training follows nnU-Net's recipe in
miniature: PlainConvUNet, SGD (momentum 0.99, Nesterov), poly LR schedule, CE + Dice loss,
foreground oversampling, no mirroring (TotalSegmentator uses nnUNetTrainerNoMirroring).

Usage (local):
    python -I train.py --split ../../../data_training_privacy/splits/split_1.json --name split1_baseline
Usage (Colab): see README.md.

Outputs in <out_dir>/<name>/ (default out_dir: data_training_privacy/runs):
    checkpoint_ep0025.pth ...  full checkpoints at --save_at epochs, nnU-Net layout:
                               network_weights, optimizer_state (incl. momentum buffers),
                               grad_scaler_state, logging, current_epoch, init_args, trainer_name
    checkpoint_latest.pth      for --resume (e.g. after a Colab disconnect)
    trained_on.json            the scans actually trained on = MEMBERSHIP LIST, keep private
    eval_log.json              (with --eval) mean Dice / loss on members vs non-members per checkpoint
    train_log.csv, config.json
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from early_stopping import EarlyStopping, load_validation_protocol
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code_torch21"))
from common import DATA_DIR, NUM_CLASSES, ORGANS  # noqa: E402
from model_utils import (build_network, compute_norm_stats, dice_ce_loss, dice_per_class,  # noqa: E402
                         normalise, predict_logits)

TRAINER_NAME = "MiniTotalSegTrainer_NoMirroring"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, help="split_k.json from make_splits.py")
    p.add_argument("--name", required=True, help="run name, e.g. split1_baseline")
    p.add_argument("--data_dir", default=str(DATA_DIR / "preprocessed"), help="folder with <id>.npz")
    p.add_argument("--out_dir", default=str(DATA_DIR / "runs"))
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--save_at", default="25,50,100,200,300", help="epochs at which to keep a checkpoint")
    p.add_argument("--iters_per_epoch", type=int, default=0, help="0 = one pass over members (ceil(n/batch))")
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--features", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=3e-5)
    p.add_argument("--aug", choices=["light", "none"], default="light")
    p.add_argument("--oversample_fg", type=float, default=0.33)
    p.add_argument("--n_members", type=int, default=0, help="train on only this many members (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--eval", action="store_true", help="evaluate members vs non-members at each save")
    p.add_argument("--resume", action="store_true", help="continue from checkpoint_latest.pth")
    p.add_argument("--validation_protocol", required=True)
    return p.parse_args()


# --- data ------------------------------------------------------------------------------------

class Scan:
    def __init__(self, image_id, ct_norm, label, patch, pad_value):
        pad = [(0, max(0, patch - s)) for s in label.shape]
        self.id = image_id
        self.shape_orig = label.shape
        self.ct = np.pad(ct_norm, pad, constant_values=pad_value)
        self.label = np.pad(label, pad, constant_values=0).astype(np.int64)
        self.fg = np.argwhere(self.label > 0)


def load_npz(data_dir, image_id):
    d = np.load(Path(data_dir) / f"{image_id}.npz")
    return d["ct"], d["label"]


def sample_patch(scan, patch, rng, force_fg):
    shape = np.array(scan.label.shape)
    if force_fg and len(scan.fg):
        centre = scan.fg[rng.integers(len(scan.fg))]
        start = np.clip(centre - patch // 2, 0, shape - patch)
    else:
        start = np.array([rng.integers(0, s - patch + 1) for s in shape])
    sl = tuple(slice(s, s + patch) for s in start)
    return scan.ct[sl], scan.label[sl]


# --- augmentation (subset of nnU-Net's default, no mirroring) --------------------------------

def _rotation(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def augment(x, y, rng):
    """x: (B,1,P,P,P) float, y: (B,P,P,P) long, on the training device."""
    b = x.shape[0]
    thetas, any_spatial = [], False
    for _ in range(b):
        m = torch.eye(3)
        if rng.random() < 0.2:
            m = _rotation(*rng.uniform(-math.pi / 6, math.pi / 6, 3)) @ m
            any_spatial = True
        if rng.random() < 0.2:
            m = m * float(rng.uniform(0.7, 1.4))
            any_spatial = True
        thetas.append(torch.cat([m, torch.zeros(3, 1)], 1))
    if any_spatial:
        theta = torch.stack(thetas).to(x.device, x.dtype)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="border",
                          align_corners=False)[:, 0].long()
    for i in range(b):
        if rng.random() < 0.1:
            x[i] = x[i] + torch.randn_like(x[i]) * math.sqrt(rng.uniform(0, 0.1))
        if rng.random() < 0.15:
            x[i] = x[i] * float(rng.uniform(0.75, 1.25))
        if rng.random() < 0.15:
            mean = x[i].mean()
            x[i] = (x[i] - mean) * float(rng.uniform(0.75, 1.25)) + mean
    return x, y


# --- evaluation ------------------------------------------------------------------------------

@torch.no_grad()
def evaluate(net, ids, data_dir, stats, patch, device):
    dices, losses = [], []
    for image_id in ids:
        ct, label = load_npz(data_dir, image_id)
        logits = predict_logits(net, normalise(ct, stats), patch, device)
        target = torch.from_numpy(label.astype(np.int64))[None]
        losses.append(float(dice_ce_loss(logits[None], target)))
        dices.append(np.nanmean(dice_per_class(logits.argmax(0).numpy(), label, NUM_CLASSES)))
    return {"mean_dice": float(np.nanmean(dices)), "mean_loss": float(np.mean(losses)), "n": len(ids)}


# --- main ------------------------------------------------------------------------------------

@torch.no_grad()
def validation_dice(net, ids, data_dir, stats, patch, device):
    """Same per-scan foreground macro Dice as the retrospective validator."""
    net.eval()
    values = []
    for image_id in ids:
        with np.load(Path(data_dir) / f"{image_id}.npz", allow_pickle=False) as z:
            ct, label = z["ct"], z["label"]
        logits = predict_logits(net, normalise(ct, stats), patch, device)
        d = dice_per_class(logits.argmax(0).numpy(), label, NUM_CLASSES)
        if not np.isfinite(d).any():
            raise ValueError("No finite validation Dice")
        values.append(float(np.nanmean(d)))
    return float(np.mean(values))


def main():
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    use_amp = device.type == "cuda"

    if args.resume or args.eval or args.n_members != 0:
        raise ValueError("Online D1 replay requires fresh training, all members and validation-only evaluation")
    split, validation_ids, required_epochs = load_validation_protocol(
        args.split, args.validation_protocol, args.epochs)
    policy = EarlyStopping()
    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=False)
    members = list(split["members"])
    validation_csv = run_dir / "validation_dice.csv"
    with validation_csv.open("x", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "validation_mean_dice"])
    (run_dir / "trained_on.json").write_text(json.dumps({"split": Path(args.split).name, "members": members}, indent=2))

    raw = [load_npz(args.data_dir, i) for i in members]
    stats = compute_norm_stats([c for c, _ in raw], [l for _, l in raw])
    pad_value = float(normalise(np.array([-1024.0]), stats)[0])
    scans = [Scan(i, normalise(c, stats), l, args.patch, pad_value) for i, (c, l) in zip(members, raw)]
    del raw

    iters = args.iters_per_epoch or math.ceil(len(scans) / args.batch)
    save_at = required_epochs  # Frozen protocol: save every validation check.
    n_fg = round(args.batch * args.oversample_fg)  # nnU-Net: the last n_fg samples of a batch are forced fg

    net = build_network(NUM_CLASSES, args.features).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.99, nesterov=True,
                          weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    logging = {"train_losses": [], "lrs": [], "epoch_start_timestamps": [], "epoch_end_timestamps": []}
    start_epoch = 0

    if args.resume and (run_dir / "checkpoint_latest.pth").exists():
        ck = torch.load(run_dir / "checkpoint_latest.pth", map_location=device, weights_only=False)
        net.load_state_dict(ck["network_weights"])
        opt.load_state_dict(ck["optimizer_state"])
        scaler.load_state_dict(ck["grad_scaler_state"])
        logging, start_epoch = ck["logging"], ck["current_epoch"]
        rng = np.random.default_rng(args.seed + start_epoch)
        print(f"Resumed at epoch {start_epoch}")

    config = {**vars(args), "device_used": str(device), "n_members_trained": len(scans),
              "iters_per_epoch": iters, "save_at": save_at, "norm_stats": stats,
              "organs": {k: v[0] for k, v in ORGANS.items()}}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Training on {len(scans)} members, {iters} iters/epoch, {args.epochs} epochs, device={device}")

    def checkpoint(epoch):
        return {
            "network_weights": net.state_dict(),
            "optimizer_state": opt.state_dict(),
            "grad_scaler_state": scaler.state_dict(),
            "logging": logging,
            "current_epoch": epoch,
            "init_args": {k: config[k] for k in ("patch", "features", "norm_stats", "organs", "aug", "split")},
            "trainer_name": TRAINER_NAME,
        }

    def save(obj, path):
        """Write to a temp file, then rename: a crash mid-save never leaves a broken checkpoint."""
        tmp = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    log_file = run_dir / "train_log.csv"
    new_log = not log_file.exists() or start_epoch == 0
    with open(log_file, "w" if new_log else "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_log:
            writer.writerow(["epoch", "train_loss", "lr", "seconds"])
        t_run = time.time()
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            lr = args.lr * (1 - epoch / args.epochs) ** 0.9
            for g in opt.param_groups:
                g["lr"] = lr
            net.train()
            losses = []
            for _ in range(iters):
                idx = rng.integers(len(scans), size=args.batch)
                patches = [sample_patch(scans[j], args.patch, rng, force_fg=k >= args.batch - n_fg)
                           for k, j in enumerate(idx)]
                x = torch.from_numpy(np.stack([p[0] for p in patches]))[:, None].to(device)
                y = torch.from_numpy(np.stack([p[1] for p in patches])).to(device)
                if args.aug == "light":
                    x, y = augment(x, y, rng)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    loss = dice_ce_loss(net(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 12)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())

            done = epoch + 1
            logging["train_losses"].append(float(np.mean(losses)))
            logging["lrs"].append(lr)
            logging["epoch_start_timestamps"].append(t0)
            logging["epoch_end_timestamps"].append(time.time())
            secs = time.time() - t0
            writer.writerow([done, f"{np.mean(losses):.4f}", f"{lr:.6f}", f"{secs:.1f}"])
            fh.flush()
            eta_h = (time.time() - t_run) / (done - start_epoch) * (args.epochs - done) / 3600
            print(f"epoch {done}/{args.epochs} loss {np.mean(losses):.4f} lr {lr:.5f} {secs:.1f}s ETA {eta_h:.2f}h",
                  flush=True)

            if done in save_at:
                save(checkpoint(done), run_dir / f"checkpoint_ep{done:04d}.pth")
                if args.eval:
                    ev = {"epoch": done,
                          "members": evaluate(net, members, args.data_dir, stats, args.patch, device),
                          "non_members": evaluate(net, split["non_members"], args.data_dir, stats, args.patch, device)}
                    ev_file = run_dir / "eval_log.json"
                    hist = json.loads(ev_file.read_text()) if ev_file.exists() else []
                    ev_file.write_text(json.dumps(hist + [ev], indent=2))
                    print(f"  eval ep{done}: members dice {ev['members']['mean_dice']:.3f} loss "
                          f"{ev['members']['mean_loss']:.3f} | non-members dice {ev['non_members']['mean_dice']:.3f} "
                          f"loss {ev['non_members']['mean_loss']:.3f}", flush=True)
            if done % 10 == 0 or done == args.epochs:
                save(checkpoint(done), run_dir / "checkpoint_latest.pth")

            # Evaluate only the frozen validation partition; never MIA test data.
            if done % policy.check_interval_epochs == 0:
                score = validation_dice(net, validation_ids, args.data_dir,
                                        stats, args.patch, device)
                stopped = policy.update(done, score)
                with validation_csv.open("a", newline="") as validation_fh:
                    csv.writer(validation_fh).writerow([done, score])
                print(f"Validation epoch {done}: Dice={score:.6f}; "
                      f"selected={policy.selected_epoch}; "
                      f"bad_checks={policy.bad_checks}/{policy.patience_checks}", flush=True)
                if stopped:
                    save(checkpoint(done), run_dir / "checkpoint_latest.pth")
                    print(f"EARLY STOP TRIGGERED at epoch {done}", flush=True)
                    break

    selection = policy.result(args.epochs)
    # Export the selected checkpoint, not the later trigger checkpoint.
    selected = run_dir / f"checkpoint_ep{policy.selected_epoch:04d}.pth"
    shutil.copyfile(selected, run_dir / "selected_checkpoint.pth")
    with (run_dir / "early_stopping_selection.json").open("x") as fh:
        json.dump(selection, fh, indent=2)
        fh.write("\n")
    print(f"SELECTED CHECKPOINT: {policy.selected_epoch}")
    print(f"ACTUAL COMPLETED EPOCH: {policy.last_epoch}")
    print(f"Finished. Outputs in {run_dir}")


if __name__ == "__main__":
    main()
