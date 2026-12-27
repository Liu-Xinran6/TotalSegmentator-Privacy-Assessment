"""Freeze a separate K4 protocol; never modify the frozen K1 inputs."""
import json
from scaling_protocol import sha, require
from multipatch import PATCHES_PER_SCAN

def freeze_multipatch_protocol(root, parent_hash):
    p = root / 'dataset_scaling_v1/protocols'
    require(sha(p/'training_n200_fixed_steps_v1.json') == parent_hash)
    path = p/'training_n200_k4_fixed_steps_v1.json'
    content = dict(scope='internal_scan_level_only', parent_protocol_sha256=parent_hash,
        patches_per_scan=PATCHES_PER_SCAN, aggregation='mean_scalar_patch_losses_before_joint_scan_clip',
        foreground_probability_per_patch=0.33, expected_patch_contributions=2600*2*PATCHES_PER_SCAN)
    if path.exists():
        require(json.loads(path.read_text()) == content)
    else:
        with path.open('x') as f:
            json.dump(content,f,indent=2,sort_keys=True); f.write('\n')
    return sha(path)
