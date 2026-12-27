"""Model, normalisation, sliding-window prediction and metrics shared by training (Phase 1)
and the attacks (Phase 2).

The network is nnU-Net's PlainConvUNet (the architecture class TotalSegmentator uses), scaled
down so that it trains on a laptop CPU.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from dynamic_network_architectures.architectures.unet import PlainConvUNet


def build_network(num_classes, features=8, n_stages=4):
    feats = [min(features * 2 ** i, 320) for i in range(n_stages)]
    return PlainConvUNet(
        input_channels=1, n_stages=n_stages, features_per_stage=feats, conv_op=nn.Conv3d,
        kernel_sizes=3, strides=[1] + [2] * (n_stages - 1), n_conv_per_stage=2,
        num_classes=num_classes, n_conv_per_stage_decoder=2, conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False,
    )


# --- intensity normalisation (as nnU-Net's CTNormalization) ---------------------------------
# The statistics are computed from the TRAINING scans' foreground voxels and stored in the
# checkpoint, exactly like nnU-Net stores them in plans.json. They are derived from members only.

def compute_norm_stats(cts, labels):
    fg = np.concatenate([ct[lab > 0] for ct, lab in zip(cts, labels) if (lab > 0).any()])
    lo, hi = np.percentile(fg, [0.5, 99.5])
    clipped = np.clip(fg, lo, hi)
    return {"lo": float(lo), "hi": float(hi), "mean": float(clipped.mean()), "std": float(clipped.std())}


def normalise(ct, stats):
    return ((np.clip(ct, stats["lo"], stats["hi"]) - stats["mean"]) / max(stats["std"], 1e-8)).astype(np.float32)


# --- loss ------------------------------------------------------------------------------------

def dice_ce_loss(logits, target, smooth=1e-5):
    """nnU-Net style: cross-entropy + (1 - soft Dice over foreground classes, per sample)."""
    ce = F.cross_entropy(logits, target)
    probs = torch.softmax(logits.float(), 1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (2, 3, 4)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = ((2 * inter + smooth) / (denom + smooth))[:, 1:].mean()
    return ce + (1 - dice)


# --- sliding-window prediction ---------------------------------------------------------------

def _starts(size, patch, step):
    if size <= patch:
        return [0]
    n = int(np.ceil((size - patch) / step)) + 1
    return sorted({int(round(s)) for s in np.linspace(0, size - patch, n)})


@torch.no_grad()
def predict_logits(net, ct_norm, patch=48, device="cpu", step_frac=0.5):
    """Sliding-window prediction with averaged overlapping tiles. Returns logits (C, X, Y, Z)."""
    net.eval()
    orig = ct_norm.shape
    pad = [(0, max(0, patch - s)) for s in orig]
    vol = np.pad(ct_norm, pad, mode="constant", constant_values=float(ct_norm.min()))
    x = torch.from_numpy(vol)[None, None].to(device)
    out = None
    count = torch.zeros(vol.shape, device=device)
    step = max(1, int(patch * step_frac))
    for sx in _starts(vol.shape[0], patch, step):
        for sy in _starts(vol.shape[1], patch, step):
            for sz in _starts(vol.shape[2], patch, step):
                tile = x[:, :, sx:sx + patch, sy:sy + patch, sz:sz + patch]
                logits = net(tile)[0].float()
                if out is None:
                    out = torch.zeros((logits.shape[0],) + vol.shape, device=device)
                out[:, sx:sx + patch, sy:sy + patch, sz:sz + patch] += logits
                count[sx:sx + patch, sy:sy + patch, sz:sz + patch] += 1
    out = out / count
    return out[:, :orig[0], :orig[1], :orig[2]].cpu()


def dice_per_class(pred, label, num_classes):
    """Dice for classes 1..C-1; NaN where the class is absent in both prediction and label."""
    d = np.full(num_classes - 1, np.nan)
    for c in range(1, num_classes):
        p, l = pred == c, label == c
        s = p.sum() + l.sum()
        if s > 0:
            d[c - 1] = 2 * (p & l).sum() / s
    return d
