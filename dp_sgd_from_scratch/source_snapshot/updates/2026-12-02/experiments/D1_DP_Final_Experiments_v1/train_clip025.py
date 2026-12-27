"""Restricted internal N200 scan-level DP-SGD fixed-step exploration, NOT a certified DP release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
from scaling_protocol import expanded_partitions, freeze_run_protocol, sha
from multipatch import mean_scan_loss, PATCHES_PER_SCAN
from multipatch_protocol import freeze_multipatch_protocol
import sys

import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS
from train_dp import DENOMINATOR, DELTA, check_model, make_loss_for_scan, run_steps

C = 0.25
TARGET_EPS = 4.258932856308193
N = 200
Q = 2 / N
EPOCHS = 100
STEPS = 26 * EPOCHS
PLANNED_STEPS = 26 * 300


def frozen_partitions(root):
    source = root / 'bundle/splits/split_1.json'
    proto = root / 'protocol_split1_600ep_v1/protocol.json'
    mia = root / 'protocol_split1_600ep_v1/mia_splits/split_1.json'
    p = json.loads(proto.read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != p['source_sha256']:
        raise ValueError('Source split hash mismatch')
    s = json.loads(source.read_text())
    a = json.loads(mia.read_text())
    members = s['members']
    val = p['validation_ids']
    test = p['mia_test_nonmember_ids']
    groups = [members, val, test]
    if [len(g) for g in groups] != [51, 10, 41]:
        raise ValueError('Unexpected partition sizes')
    for group in groups:
        if len(set(group)) != len(group) or any(not isinstance(i, str) or not i or Path(i).name != i or i in ('.', '..') for i in group):
            raise ValueError('Invalid or duplicate scan ID')
    m, v, t = map(set, groups)
    if m & v or m & t or v & t or v | t != set(s['non_members']):
        raise ValueError('Disjointness / coverage check failed')
    if set(a['members']) != m or set(a['non_members']) != t or len(a['members']) != 51 or len(a['non_members']) != 41:
        raise ValueError('MIA partition mismatch')
    return members, val, test


def make_rngs(device):
    # Independent secret entropy for each stream. Standard NumPy/PyTorch PRNGs;
    # this is NOT a secure Gaussian implementation or floating-point DP audit.
    patch = np.random.default_rng(secrets.randbits(128))
    aug = np.random.default_rng(secrets.randbits(128))
    sample = np.random.default_rng(secrets.randbits(128))
    noise = torch.Generator(device=device).manual_seed(secrets.randbits(63))
    torch.manual_seed(secrets.randbits(63))  # augment() also uses torch.randn_like
    return patch, aug, sample, noise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--mode', choices=['control', 'dp'], required=True)
    p.add_argument('--scale', type=Path, required=True)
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
    from opacus.accountants.utils import get_noise_multiplier
    torch.set_num_threads(2)
    device = torch.device('cuda')
    original, old_val, test = frozen_partitions(root)
    members, val, paths, hashes = expanded_partitions(root, args.scale.resolve(), original, old_val, test)
    print('Expanded partition validation: PASS (200 train, 10 validation, 41 reserved test)', flush=True)
    calibrated_sigma = get_noise_multiplier(target_epsilon=TARGET_EPS, target_delta=DELTA,
        sample_rate=Q, steps=STEPS, accountant='rdp')
    audit = RDPAccountant()
    for _ in range(STEPS):
        audit.step(noise_multiplier=calibrated_sigma, sample_rate=Q)
    bound = float(audit.get_epsilon(delta=DELTA))
    if not np.isfinite(bound) or bound > TARGET_EPS or abs(calibrated_sigma - .885010) > 1e-5:
        raise ValueError('Unexpected calibration; review before training')
    if not (root / "dataset_scaling_v1/protocols/training_n200_fixed_steps_v1.json").is_file():
        raise FileNotFoundError("Original frozen K1 protocol required")
    parent_hash = freeze_run_protocol(root, hashes, calibrated_sigma, bound)
    if parent_hash != '2ccc110c27f0d28aee65a3c04b433dd8e3db4d01aba5d6184c09088e57b4d44c':
        raise ValueError('Parent protocol differs from completed K1 run')
    parent_k4 = root / 'dataset_scaling_v1/protocols/training_n200_k4_fixed_steps_v1.json'
    if not parent_k4.is_file():
        raise FileNotFoundError('Completed K4 protocol required')
    k4_hash = freeze_multipatch_protocol(root, parent_hash)
    child = dict(scope='restricted_internal_exploratory', parent_k4_sha256=k4_hash,
                 C=C, mode=args.mode, sigma=calibrated_sigma if args.mode == 'dp' else 0.,
                 q=Q, steps=STEPS, delta=DELTA if args.mode == 'dp' else None)
    protocol_file = root / 'dataset_scaling_v1/protocols' / f'training_n200_k4_c025_{args.mode}_v1.json'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text()) != child:
            raise ValueError('C ablation protocol conflict')
    else:
        with protocol_file.open('x') as out:
            json.dump(child, out, indent=2, sort_keys=True)
            out.write('\n')
    protocol_hash = sha(protocol_file)
    print(f'Fixed budget calibration: PASS; q={Q}; sigma={calibrated_sigma:.12f}; epsilon={bound:.9f}', flush=True)

    def load_scan(i):
        with np.load(paths[i], allow_pickle=False) as d:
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
    single_patch_loss = make_loss_for_scan(net, scans, 48, device, sample_patch, augment, dice_ce_loss, patch_rng, aug_rng)
    loss = mean_scan_loss(single_patch_loss)
    sigma = calibrated_sigma if args.mode == 'dp' else 0.0
    acc = RDPAccountant() if sigma else None
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    print(f'Internal N200 K4 exploration: {args.mode}; {STEPS} steps; C={C}; q={Q}; sigma={sigma}; patches_per_scan={PATCHES_PER_SCAN}', flush=True)
    curve = []
    # Fixed evaluation schedule; never use validation results to change this run.
    for done in (650, 1300, 1950, 2600):
        run_steps(net, opt, loss, len(scans), 650, sigma, sample_rng,
                  noise_rng if sigma else None, acc, planned_steps=PLANNED_STEPS,
                  start_step=done - 650, sample_rate=Q, max_grad_norm=C)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError('Nonfinite model; internal failed exploration; do not release')
        count = sum(t[2] for t in acc.history) if acc is not None else None
        if count is not None and count != done:
            raise RuntimeError('Accountant step mismatch')
        epsilon = float(acc.get_epsilon(delta=DELTA)) if acc is not None else None
        if epsilon is not None and (not np.isfinite(epsilon) or epsilon > TARGET_EPS):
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
        curve.append({'reference_epoch': done // 26, 'expected_passes': done * 2 / N, 'steps': done, 'accounted_steps': count,
                      'accounted_epsilon': epsilon, 'validation_dice': float(np.mean(dices))})
        print(json.dumps(curve[-1]), flush=True)
    (args.output / 'validation_curve.json').write_text(json.dumps(curve, indent=2) + '\n')
    summary = {'scope': 'internal_scan_level_research_exploration_not_certified_DP',
               'mode': args.mode, 'n_train': N, 'patches_per_scan': PATCHES_PER_SCAN,
               'expected_patch_contributions': STEPS * 2 * PATCHES_PER_SCAN,
               'parent_protocol_sha256': parent_hash, 'steps': STEPS, 'reference_epochs': EPOCHS,
               'expected_passes': STEPS * 2 / N, 'expected_scan_contributions': STEPS * 2,
               'protocol_sha256': protocol_hash, 'target_epsilon': TARGET_EPS if sigma else None,
               'planned_lr_horizon_steps': PLANNED_STEPS, 'q': Q, 'fixed_denominator': DENOMINATOR,
               'C': C, 'sigma': sigma, 'delta': DELTA if sigma else None,
               'accounted_steps': count, 'accounted_epsilon': epsilon,
               'validation_dice': float(np.mean(dices)),
               'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
    ck = {'network_weights': net.state_dict(), 'optimizer_state': opt.state_dict(),
          'grad_scaler_state': {}, 'logging': {}, 'current_epoch': EPOCHS,
          'init_args': {'patch': 48, 'features': 8, 'norm_stats': dict(FIXED_HU_STATS),
                        'organs': {k: v[0] for k, v in ORGANS.items()}, 'aug': 'light', 'split': 'split_n200_v1.json'},
          'trainer_name': 'MiniTotalSegTrainer_DPResearchPilot', 'privacy_accounting': summary}
    path = args.output / 'checkpoint_ep0100.pth'
    tmp = path.with_suffix('.tmp')
    torch.save(ck, tmp)
    os.replace(tmp, path)
    (args.output / 'pilot_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    print('N200 K4 C025 EXPLORATION: PASS (execution only, internal results)', flush=True)


if __name__ == '__main__':
    main()
