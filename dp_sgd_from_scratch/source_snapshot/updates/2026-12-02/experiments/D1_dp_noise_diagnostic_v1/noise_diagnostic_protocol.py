"""Freeze a diagnostic protocol without modifying the original N200 experiment.

All metadata is restricted to the HPC. This is a conditional, scan-level research
mechanism only. Never publish per-scan identifiers or the checkpoint/optimizer state.
"""
import hashlib
import json
from pathlib import Path


REFERENCE_TARGET_EPS = 4.258932856308193


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_diagnostic_protocol(root, hashes, sigma, epsilon, target_epsilon):
    if target_epsilon not in (8.0, 20.0):
        raise ValueError('Unapproved diagnostic epsilon')
    p = root / 'dataset_scaling_v1/protocols'
    reference = p / 'training_n200_fixed_steps_v1.json'
    baseline = json.loads(reference.read_text())
    # Reject data partition or preprocessing changes, and inconsistent reference.
    expected = dict(n_train=200, steps=2600, q=.01, denominator=2, C=1,
                    delta=1e-5, lr=.01, momentum=.99,
                    lr_horizon_steps=7800,
                    validation_steps=[650,1300,1950,2600])
    for key, value in expected.items():
        if baseline.get(key) != value:
            raise ValueError(f'Original frozen protocol mismatch: {key}')
    if (baseline.get('input_sha256') != hashes
            or baseline.get('split_sha256') != digest(p / 'split_n200_v1.json')
            or abs(baseline.get('sigma', float('nan')) - .885010) > 1e-5
            or not (4.24 <= baseline.get('accounted_epsilon', float('nan')) <= REFERENCE_TARGET_EPS + 1e-5)):
        raise ValueError('Input hashes / split / original privacy baseline mismatch')
    if not (0 < epsilon <= target_epsilon + 1e-8 and 0 < sigma < baseline['sigma']):
        raise ValueError('Unexpected diagnostic noise / accounting')
    obj = dict(expected, scope='internal_scan_level_noise_diagnostic_not_certified_DP',
               target_epsilon=target_epsilon, sigma=sigma, accounted_epsilon=epsilon,
               split_sha256=baseline['split_sha256'], input_sha256=hashes,
               reference_protocol_sha256=digest(reference),
               note='Single experimental mechanism only; do not aggregate guarantees across runs')
    path = p / f'training_n200_noise_diag_eps{int(target_epsilon)}_v1.json'
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Existing diagnostic protocol differs: no overwrite allowed')
    else:
        with path.open('x') as out:
            json.dump(obj,out,indent=2,sort_keys=True)
            out.write('\n')
    return digest(path)
