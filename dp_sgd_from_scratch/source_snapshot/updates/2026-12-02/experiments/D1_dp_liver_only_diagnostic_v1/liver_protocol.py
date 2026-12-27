"""Frozen liver-only protocol logic: no private IDs or weights in source."""
import hashlib
import json
from pathlib import Path


BASE_EXPECTED = dict(n_train=200, steps=2600, q=.01, denominator=2, C=1,
                     delta=1e-5, lr=.01, momentum=.99,
                     lr_horizon_steps=7800,
                     validation_steps=[650, 1300, 1950, 2600])


def liver_label_id(organs):
    """Use the official local code's ORGANS mapping, not a guessed integer."""
    labels = []
    for key, value in organs.items():
        if isinstance(value, (tuple, list)) and len(value) >= 1:
            name = value[0]
            if isinstance(name, str) and name.casefold().strip() == 'liver':
                labels.append(int(key))
    if len(labels) != 1 or not 1 <= labels[0] <= 10:
        raise ValueError('Expected exactly one liver label in local ORGANS; review manually')
    return labels[0]


def binary_labels(label, liver_id):
    import numpy as np
    if not isinstance(liver_id, int) or not 1 <= liver_id <= 10:
        raise ValueError('Invalid liver label')
    if not isinstance(label, np.ndarray) or label.ndim != 3 or label.dtype.kind not in 'ui':
        raise ValueError('Expected 3D integer label map')
    if label.size == 0 or int(label.max()) > 10:
        raise ValueError('Unexpected label range')
    return (label == liver_id).astype(np.uint8)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_reference(root, hashes):
    base_dir = root / 'dataset_scaling_v1/protocols'
    reference = base_dir / 'training_n200_fixed_steps_v1.json'
    obj = json.loads(reference.read_text())
    for key, expected in BASE_EXPECTED.items():
        if obj.get(key) != expected:
            raise ValueError(f'Original frozen protocol mismatch: {key}')
    if obj.get('input_sha256') != hashes or obj.get('split_sha256') != sha(base_dir / 'split_n200_v1.json'):
        raise ValueError('Frozen input hash or split mismatch')
    if not .88499 <= obj.get('sigma', -1) <= .88502 or not 4.24 <= obj.get('accounted_epsilon', -1) <= 4.26:
        raise ValueError('Unexpected original privacy baseline')
    return obj, sha(reference)


def freeze_liver_protocol(root, hashes, liver_id, mode, sigma, epsilon):
    if mode not in ('control','dp') or not 1 <= liver_id <= 10:
        raise ValueError('Invalid liver diagnostic mode/label')
    base, ref_hash = ensure_reference(root, hashes)
    if mode == 'dp':
        if abs(sigma - base['sigma']) > 1e-10 or abs(epsilon - base['accounted_epsilon']) > 1e-7:
            raise ValueError('DP mechanism does not match frozen N200 calibration')
    elif sigma != 0.0 or epsilon is not None:
        raise ValueError('Control cannot have a privacy budget')
    obj = dict(BASE_EXPECTED,
               scope='restricted_scan_level_liver_diagnostic_not_certified_DP',
               target='liver_vs_background',
               original_liver_label=int(liver_id),
               n_output_classes=2, patch_policy='liver_binary_foreground_sampling',
               augmentation='unchanged_light', loss='unchanged_dice_ce',
               data='same_N200_K1', mode=mode,
               sigma=float(sigma), accounted_epsilon=epsilon,
               split_sha256=base['split_sha256'], input_sha256=hashes,
               original_reference_protocol_sha256=ref_hash,
               caveat='Single run; scan-level; no patient-level/end-to-end guarantee')
    path = root / 'dataset_scaling_v1/protocols' / f'training_n200_liver_{mode}_v1.json'
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Liver protocol conflict: refuse to overwrite')
    else:
        with path.open('x') as out:
            json.dump(obj,out,indent=2,sort_keys=True)
            out.write('\n')
    return sha(path)
