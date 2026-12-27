"""Restricted internal scan-level DP-SGD feasibility pilot, NOT a certified DP release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys

import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS
from train_dp import C, DELTA, check_model, make_loss_for_scan, run_steps
from train_dp_pilot import frozen_partitions, make_rngs

EPOCHS = 100  # nominal exposure-equivalent epochs, not full passes
STEPS = 650
PLANNED_STEPS = 1950
Q = 8 / 51
DENOMINATOR = 8.0
SIGMA = 4.501953125
TARGET_EPSILON = 4.258932856308193
CHECKPOINT_STEPS = (163, 325, 488, 650)
STEP_SCALE = 4


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['control', 'dp'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError('Refuse to overwrite pilot output')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on an allocated GPU')
    root = args.root.resolve()
    sys.path.insert(0, str(root / 'code_torch21'))
    from common import NUM_CLASSES, ORGANS
    from model_utils import build_network, dice_ce_loss, normalise, predict_logits, dice_per_class
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    torch.set_num_threads(2)
    device = torch.device('cuda')
    members, val, _ = frozen_partitions(root)
    print('Frozen partition validation: PASS (51 train, 10 validation, 41 reserved test)', flush=True)
    data = root / 'bundle/preprocessed'

    def load_scan(i):
        with np.load(data / (i + '.npz'), allow_pickle=False) as d:
            ct, lab = d['ct'], d['label']
        if ct.ndim != 3 or ct.shape != lab.shape or not np.isfinite(ct).all() or lab.dtype.kind not in 'ui' or lab.min() < 0 or lab.max() >= NUM_CLASSES:
            raise ValueError('Invalid preprocessed scan; internal run only')
        return normalise(ct, FIXED_HU_STATS), lab

    scans = [Scan(i, *load_scan(i), 48, -1.0) for i in members]
    torch.manual_seed(0)  # public, data-independent initial weights in both arms
    net = build_network(NUM_CLASSES, 8).to(device).float()
    check_model(net)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.99, nesterov=True, weight_decay=3e-5)
    patch_rng, aug_rng, sample_rng, noise_rng = make_rngs(device)
    loss = make_loss_for_scan(net, scans, 48, device, sample_patch, augment, dice_ce_loss, patch_rng, aug_rng)
    sigma = SIGMA if args.mode == 'dp' else 0.0
    acc = RDPAccountant() if sigma else None
    if acc is not None:
        planned = RDPAccountant()
        for _ in range(STEPS):
            planned.step(noise_multiplier=sigma, sample_rate=Q)
        planned_epsilon = planned.get_epsilon(delta=DELTA)
        if not np.isfinite(planned_epsilon) or planned_epsilon > TARGET_EPSILON:
            raise RuntimeError("Calibrated budget exceeds target; do not train")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    print(f'Internal batch8 exploration: {args.mode}; {STEPS} steps; C={C}; q={Q}; sigma={sigma}', flush=True)
    curve = []
    # Fixed evaluation schedule; never use validation results to change this run.
    start = 0
    for done in CHECKPOINT_STEPS:
        run_steps(net, opt, loss, len(scans), done - start, sigma, sample_rng,
                  noise_rng if sigma else None, acc, planned_steps=PLANNED_STEPS,
                  start_step=start, sample_rate=Q,
                  expected_batch_size=DENOMINATOR, step_scale=STEP_SCALE)
        start = done
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError('Nonfinite model; internal failed exploration; do not release')
        count = sum(t[2] for t in acc.history) if acc is not None else None
        if count is not None and count != done:
            raise RuntimeError('Accountant step mismatch')
        epsilon = float(acc.get_epsilon(delta=DELTA)) if acc is not None else None
        if epsilon is not None and (not np.isfinite(epsilon) or epsilon > TARGET_EPSILON):
            raise RuntimeError('Unexpected accounted budget')
        dices = []
        with torch.no_grad():
            for i in val:
                ct, lab = load_scan(i)
                logits = predict_logits(net, ct, 48, device)
                dice = float(np.nanmean(dice_per_class(logits.argmax(0).numpy(), lab, NUM_CLASSES)))
                if not np.isfinite(dice):
                    raise ValueError('Nonfinite validation Dice')
                dices.append(dice)
        curve.append({'nominal_epoch': done * DENOMINATOR / 52,
                      'expected_scan_contributions': done * int(DENOMINATOR),
                      'steps': done, 'accounted_steps': count,
                      'accounted_epsilon': epsilon, 'validation_dice': float(np.mean(dices))})
        print(json.dumps(curve[-1]), flush=True)
    (args.output / 'validation_curve.json').write_text(json.dumps(curve, indent=2) + '\n')
    summary = {'scope': 'internal_scan_level_research_exploration_not_certified_DP',
               'mode': args.mode, 'steps': STEPS, 'nominal_epochs': EPOCHS,
               'planned_lr_horizon_steps': PLANNED_STEPS, 'q': Q, 'fixed_denominator': DENOMINATOR,
               'expected_scan_contributions': STEPS * int(DENOMINATOR),
               'lr': 0.01, 'momentum': 0.99, 'target_epsilon': TARGET_EPSILON if sigma else None,
               'C': C, 'sigma': sigma, 'delta': DELTA if sigma else None,
               'accounted_steps': count, 'accounted_epsilon': epsilon,
               'validation_dice': float(np.mean(dices)),
               'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
    ck = {'network_weights': net.state_dict(), 'optimizer_state': opt.state_dict(),
          'grad_scaler_state': {}, 'logging': {}, 'current_epoch': EPOCHS,
          'init_args': {'patch': 48, 'features': 8, 'norm_stats': dict(FIXED_HU_STATS),
                        'organs': {k: v[0] for k, v in ORGANS.items()}, 'aug': 'light', 'split': 'split_1.json'},
          'trainer_name': 'MiniTotalSegTrainer_DPResearchPilot', 'privacy_accounting': summary}
    path = args.output / 'checkpoint_ep0100.pth'
    tmp = path.with_suffix('.tmp')
    torch.save(ck, tmp)
    os.replace(tmp, path)
    (args.output / 'pilot_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    print('BATCH8 EXPLORATION: PASS (execution only, internal results)', flush=True)


if __name__ == '__main__':
    main()
