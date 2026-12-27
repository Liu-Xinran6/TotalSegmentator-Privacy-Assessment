"""Synthetic-only integration gate for the D1 scan-level DP-SGD research prototype.
Real-data CLI is intentionally not enabled until the feasibility tests are reviewed.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS, sample_poisson, private_step

Q = 2 / 51
DENOMINATOR = 2.0
C = 1.0
DELTA = 1e-5
SIGMAS = {4: 4.091796875, 8: 2.33154296875}


def make_loss_for_scan(model, scans, patch, device, sample_patch, augment,
                       dice_ce_loss, patch_rng, augmentation_rng):
    def loss_for_scan(i):
        # Independent per-record foreground decision; not the position in a batch.
        x_np, y_np = sample_patch(scans[i], patch, patch_rng,
                                  force_fg=bool(patch_rng.random() < 0.33))
        x = torch.from_numpy(np.ascontiguousarray(x_np))[None, None].to(device)
        y = torch.from_numpy(np.ascontiguousarray(y_np))[None].long().to(device)
        x, y = augment(x, y, augmentation_rng)
        return dice_ce_loss(model(x), y)
    return loss_for_scan


def check_model(model):
    if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError('BatchNorm is not supported')
    # Conservative gate: this architecture is expected to have no persistent buffers.
    if list(model.named_buffers()):
        raise ValueError('Unexpected model buffers: inspect before private training')
    if not all(p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError('Expected FP32 parameters')


def run_steps(model, optimizer, loss_for_scan, n_records, steps, sigma,
              sample_rng, generator, accountant, lr=0.01, planned_steps=None, start_step=0,
              sample_rate=Q, expected_batch_size=DENOMINATOR, step_scale=1):
    """Fixed schedule; sample count only controls iteration over the record set.
    No unnoised loss logging; no data-dependent stopping. Caller owns release policy.
    """
    planned_steps = steps if planned_steps is None else planned_steps
    if not (0 <= start_step < start_step + steps <= planned_steps):
        raise ValueError('Invalid public step schedule')
    if not isinstance(step_scale, int) or step_scale < 1:
        raise ValueError("Invalid public schedule scale")
    if not (0 < sample_rate <= 1 and expected_batch_size > 0):
        raise ValueError("Invalid fixed sampling parameters")
    model.train()
    for t in range(start_step, start_step + steps):
        # Match original nominal-epoch polynomial LR when 26 logical steps/epoch.
        epoch = (t * step_scale) // 26
        total_epochs = (planned_steps * step_scale + 25) // 26
        for group in optimizer.param_groups:
            group['lr'] = lr * (1 - epoch / total_epochs) ** 0.9
        idx = sample_poisson(n_records, sample_rate, sample_rng)
        private_step(model, optimizer, idx, loss_for_scan, max_grad_norm=C,
                     noise_multiplier=sigma, expected_batch_size=expected_batch_size,
                     sample_rate=sample_rate, generator=generator, accountant=accountant)


def checkpoint(model, optimizer, patch, features, organs, steps, sigma, epsilon):
    # Internal evaluation only: retain momentum for existing A4 evaluation code.
    # Do not release this artifact or any membership sidecar.
    return {'network_weights': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
            'grad_scaler_state': {}, 'logging': {}, 'current_epoch': steps // 26,
            'init_args': {'patch': patch, 'features': features,
                          'norm_stats': dict(FIXED_HU_STATS), 'organs': organs,
                          'aug': 'light', 'split': 'synthetic'},
            'trainer_name': 'MiniTotalSegTrainer_DPPrototype',
            'privacy_accounting': {'steps': steps, 'q': Q, 'C': C, 'delta': DELTA,
                                   'sigma': sigma, 'accounted_epsilon': epsilon,
                                   'synthetic_only': True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--patch', type=int, choices=[16, 48], default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError('Do not overwrite an existing integration result')
    sys.path.insert(0, str(args.root.resolve() / 'code_torch21'))
    from common import NUM_CLASSES, ORGANS
    from model_utils import build_network, dice_ce_loss, normalise, predict_logits
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        torch.cuda.reset_peak_memory_stats()
    # Fixed seeds are ONLY for synthetic tests. Never use these seeds on private scans.
    torch.manual_seed(102)
    patch_rng = np.random.default_rng(103)
    augmentation_rng = np.random.default_rng(104)
    sample_rng = np.random.default_rng(105)
    generator = torch.Generator(device=device).manual_seed(106)
    synthetic_rng = np.random.default_rng(107)
    patch = args.patch
    scans = []
    for i in range(51):
        shape = (patch, patch, patch + 8)
        ct = synthetic_rng.uniform(-1024, 2000, size=shape).astype(np.float32)
        labels = np.zeros(shape, dtype=np.uint8)
        labels[2:patch//2+2, 2:patch//2+2, 2:patch//2+2] = 1 + i % (NUM_CLASSES-1)
        scans.append(Scan(str(i), normalise(ct, FIXED_HU_STATS), labels, patch, -1.0))
    net = build_network(NUM_CLASSES, 8).to(device).float()
    check_model(net)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.99, nesterov=True, weight_decay=3e-5)
    loss = make_loss_for_scan(net, scans, patch, device, sample_patch, augment,
                              dice_ce_loss, patch_rng, augmentation_rng)
    sigma = SIGMAS[8]
    # Exercise forced empty and nonempty cases on a separate synthetic model trajectory.
    # This forced schedule is NOT Poisson and is not a privacy-calibrated experiment.
    test_acc = RDPAccountant()
    before = [p.detach().clone() for p in net.parameters()]
    for indices in ([0, 1], []):
        private_step(net, opt, indices, loss, max_grad_norm=C, noise_multiplier=sigma,
                     expected_batch_size=DENOMINATOR, sample_rate=Q,
                     generator=generator, accountant=test_acc)
    assert sum(t[2] for t in test_acc.history) == 2
    assert any(not torch.equal(a, b) for a,b in zip(before, net.parameters()))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    print('3D forced nonempty and empty update tests: PASS', flush=True)
    # Fresh model and accountant for actual Bernoulli-sampled synthetic smoke run.
    torch.manual_seed(108)
    net = build_network(NUM_CLASSES, 8).to(device).float()
    check_model(net)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.99, nesterov=True, weight_decay=3e-5)
    loss = make_loss_for_scan(net, scans, patch, device, sample_patch, augment,
                              dice_ce_loss, patch_rng, augmentation_rng)
    acc = RDPAccountant()
    steps = 4
    run_steps(net, opt, loss, len(scans), steps, sigma, sample_rng, generator, acc)
    assert sum(t[2] for t in acc.history) == steps
    epsilon = acc.get_epsilon(delta=DELTA)
    assert np.isfinite(epsilon) and 0 <= epsilon <= 8
    assert all(torch.isfinite(p).all() for p in net.parameters())
    print(f'Poisson logical steps: {steps}; accounted steps: {sum(t[2] for t in acc.history)}', flush=True)
    print(f'Synthetic RDP epsilon (delta={DELTA:g}): {epsilon:.9f}', flush=True)
    # Same keys used by attacks.py; compare reconstructed network and inference.
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'synthetic_checkpoint.pth'
    ck = checkpoint(net, opt, patch, 8, {k:v[0] for k,v in ORGANS.items()}, steps, sigma, epsilon)
    torch.save(ck, path)
    loaded = torch.load(path, map_location='cpu', weights_only=False)
    rebuilt = build_network(NUM_CLASSES, loaded['init_args']['features']).to(device)
    rebuilt.load_state_dict(loaded['network_weights'])
    assert all(torch.equal(v.cpu(), loaded['network_weights'][k]) for k,v in net.state_dict().items())
    state = loaded['optimizer_state']['state']
    momentum = torch.cat([(state[i]['momentum_buffer'] if i in state else torch.zeros_like(p.cpu())).flatten()
                           for i,p in enumerate(rebuilt.parameters())])
    assert torch.isfinite(momentum).all()
    # Inference on synthetic CT only; source MIA full run is not executed here.
    pred = predict_logits(rebuilt, scans[0].ct, patch, device)
    assert pred.shape[0] == NUM_CLASSES and torch.isfinite(pred).all()
    print('Checkpoint reload, momentum layout and synthetic inference: PASS', flush=True)
    info = {'synthetic_only': True, 'device': args.device, 'patch': patch,
            'steps': steps, 'accounted_steps': sum(t[2] for t in acc.history),
            'epsilon': epsilon, 'delta': DELTA, 'sigma': sigma,
            'torch_version': str(torch.__version__)}
    if device.type == 'cuda':
        info['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        print(f"Peak allocated CUDA memory (MiB): {info['peak_allocated_mib']:.1f}")
    (args.output / 'integration_summary.json').write_text(json.dumps(info, indent=2)+'\n')
    print('3D SYNTHETIC INTEGRATION: PASS')


if __name__ == '__main__':
    main()
