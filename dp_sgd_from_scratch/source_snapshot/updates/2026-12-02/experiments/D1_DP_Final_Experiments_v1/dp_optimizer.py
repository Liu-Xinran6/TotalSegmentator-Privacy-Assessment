"""Research prototype: one independently sampled scan contributes at most one clipped gradient.
No raw gradients, losses, sample IDs or RNG state should be released.
The caller must supply independent per-scan losses and independent random streams.
"""
import math
import torch

# Candidate fixed intensity transform for HU data; independent of private records.
FIXED_HU_STATS = {"lo": -1024.0, "hi": 2000.0, "mean": 488.0, "std": 1512.0}


def sample_poisson(n_records, sample_rate, rng):
    """Independent Bernoulli inclusion; no resampling when the batch is empty."""
    if n_records < 0 or not 0 < sample_rate <= 1:
        raise ValueError("Invalid sampling configuration")
    return [i for i, u in enumerate(rng.random(n_records)) if u < sample_rate]


@torch.no_grad()
def clip_scan_gradient(grads, max_grad_norm):
    """Clip the joint L2 norm across all parameter tensors, not each tensor."""
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0 or not grads:
        raise ValueError("Invalid clipping configuration")
    n = torch.stack([g.detach().double().square().sum() for g in grads]).sum().sqrt()
    if not torch.isfinite(n):
        raise FloatingPointError("Non-finite gradient; do not release failed run")
    scale = min(1.0, max_grad_norm / max(float(n), 1e-30))
    return [g.detach() * scale for g in grads]


@torch.no_grad()
def noisy_average(sums, max_grad_norm, noise_multiplier, expected_batch_size, generator):
    """Add independent Gaussian noise to each coordinate before fixed normalization."""
    if (not math.isfinite(noise_multiplier) or noise_multiplier < 0
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0
            or not math.isfinite(expected_batch_size) or expected_batch_size <= 0):
        raise ValueError("Invalid noise configuration")
    if noise_multiplier > 0 and generator is None:
        raise ValueError("Supply a dedicated noise generator")
    result = []
    for g in sums:
        if noise_multiplier > 0:
            noise = torch.randn(g.shape, device=g.device, dtype=g.dtype, generator=generator)
            g = g + noise * (noise_multiplier * max_grad_norm)
        result.append(g / expected_batch_size)
    return result


def private_step(model, optimizer, scan_indices, loss_for_scan, *, max_grad_norm,
                 noise_multiplier, expected_batch_size, sample_rate, generator,
                 accountant=None):
    """One logical step, including an empty batch. Noise=0 is a non-DP clipped control.

    loss_for_scan(i) must compute a fresh scalar loss for record i only. No public
    logging of sample selection or unnoised losses. The caller must ensure no
    cross-record state, fixed public q/denominator/step count, and valid preprocessing.
    """
    indices = tuple(scan_indices)
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate scan in a logical batch")
    if not 0 < sample_rate <= 1:
        raise ValueError("Invalid sampling rate")
    if not math.isfinite(noise_multiplier) or noise_multiplier < 0:
        raise ValueError("Invalid noise multiplier")
    if noise_multiplier > 0 and accountant is None:
        raise ValueError("No privacy accountant supplied")
    if noise_multiplier == 0 and accountant is not None:
        raise ValueError("Non-private control has no finite DP budget")
    params = [p for p in model.parameters() if p.requires_grad]
    opt_params = [p for group in optimizer.param_groups for p in group['params']]
    if len(opt_params) != len(params) or {id(p) for p in opt_params} != {id(p) for p in params}:
        raise ValueError("Optimizer must cover exactly all trainable parameters")
    optimizer.zero_grad(set_to_none=True)
    sums = [torch.zeros_like(p) for p in params]
    for index in indices:
        loss = loss_for_scan(index)
        # Unused decoder heads contribute zero before joint clipping.
        # They still receive Gaussian noise as part of the full parameter vector.
        raw_grads = torch.autograd.grad(loss, params, allow_unused=True)
        grads = [g if g is not None else torch.zeros_like(p)
                 for p, g in zip(params, raw_grads)]
        clipped = clip_scan_gradient(grads, max_grad_norm)
        with torch.no_grad():
            for total, grad in zip(sums, clipped):
                total.add_(grad)
    # Do not skip empty batches: noise and accounting still occur.
    averages = noisy_average(sums, max_grad_norm, noise_multiplier,
                             expected_batch_size, generator)
    for p, g in zip(params, averages):
        p.grad = g
    optimizer.step()
    if accountant is not None:
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    optimizer.zero_grad(set_to_none=True)
