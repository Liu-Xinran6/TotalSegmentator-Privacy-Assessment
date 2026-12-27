"""Separate Auto-S protocol, without changing frozen Flat liver reference."""
import json
from pathlib import Path
from liver_protocol import BASE_EXPECTED, ensure_reference, sha
from dp_optimizer_autos import AUTO_S_GAMMA


def freeze_autos_protocol(root, hashes, liver_id, sigma, epsilon):
    if not 1 <= liver_id <= 10:
        raise ValueError("Liver ID invalid")
    base, ref_hash = ensure_reference(root, hashes)
    if abs(sigma - base['sigma']) > 1e-10 or abs(epsilon - base['accounted_epsilon']) > 1e-7:
        raise ValueError("DP accountant/reference mismatch")
    obj = dict(BASE_EXPECTED,
        scope='restricted_scan_level_liver_autos_not_certified_DP',
        target='liver_vs_background',
        original_liver_label=int(liver_id),
        n_output_classes=2,
        patch_policy='liver_binary_foreground_sampling',
        augmentation='unchanged_light', loss='unchanged_dice_ce',
        data='same_N200_K1', mode='dp', gradient_transform='auto_s',
        gamma=AUTO_S_GAMMA,
        transformed_joint_gradient_bound=1.0,
        sigma=float(sigma), accounted_epsilon=float(epsilon),
        split_sha256=base['split_sha256'], input_sha256=hashes,
        original_reference_protocol_sha256=ref_hash,
        caveat='Single run; scan-level; non-cryptographic RNG; no patient-level/end-to-end guarantee')
    path=root/'dataset_scaling_v1/protocols/training_n200_liver_dp_autos_gamma001_v1.json'
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Auto-S protocol conflict: refuse to overwrite')
    else:
        with path.open('x') as out:
            json.dump(obj,out,indent=2,sort_keys=True)
            out.write('\n')
    return sha(path)
