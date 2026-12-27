"""Internal frozen N200 partition verification; never print scan identifiers."""
import hashlib
import json
import os
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok):
    if not ok:
        raise ValueError('Expanded dataset verification failed; inspect privately')


def expanded_partitions(root, scale, original, val, test):
    p = root / 'dataset_scaling_v1/protocols'
    split = read(p / 'split_n200_v1.json')
    order = read(p / 'candidate_order_v1.json')['ordered_ids']
    extra_path = scale / 'preprocessed/scaling_v1'
    journal = read(extra_path / 'journal.json')
    members = split['members']
    all_ids = members + val + test
    require(split['n_train'] == 200 and len(members) == 200 and len(val) == 10 and len(test) == 41)
    require(all(isinstance(i,str) and re.fullmatch(r's[0-9]+',i) for i in all_ids))
    require(len(set(all_ids)) == 251 and members[:51] == original)
    require(split['validation_ids'] == val and split['mia_test_nonmember_ids'] == test)
    require(len(order) == len(set(order)) == 984 and not set(order) & set(original+val+test))
    require([r['id'] for r in journal] == order[:len(journal)])
    require(all(r['status'] in ('accepted','rejected') for r in journal))
    accepted = [r for r in journal if r['status'] == 'accepted']
    require([r['id'] for r in accepted[:149]] == members[51:])
    paths = {i: root/'bundle/preprocessed'/f'{i}.npz' for i in original+val}
    paths.update({i:extra_path/f'{i}.npz' for i in members[51:]})
    hashes = {i:sha(path) for i,path in paths.items()}
    require(all(hashes[r['id']] == r['sha256'] for r in accepted[:149]))
    return members,val,paths,hashes


def freeze_run_protocol(root, hashes, sigma, epsilon):
    p = root/'dataset_scaling_v1/protocols'
    path = p/'training_n200_fixed_steps_v1.json'
    content = dict(scope='internal_scan_level_only', n_train=200, steps=2600,
        q=2/200, denominator=2, C=1, delta=1e-5, sigma=sigma,
        accounted_epsilon=epsilon, lr=.01, momentum=.99, lr_horizon_steps=7800,
        validation_steps=[650,1300,1950,2600], split_sha256=sha(p/'split_n200_v1.json'),
        input_sha256=hashes)
    if path.exists():
        require(read(path) == content)
    else:
        # exclusive creation: runs are serial; refuse concurrent or partial record.
        with path.open('x') as f:
            json.dump(content,f,indent=2,sort_keys=True)
            f.write('\n')
    return sha(path)
