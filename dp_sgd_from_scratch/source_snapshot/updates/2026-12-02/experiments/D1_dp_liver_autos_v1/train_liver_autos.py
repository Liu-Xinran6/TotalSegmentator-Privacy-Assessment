"""Restricted N=200 K=1 liver-vs-background Auto-S DP-SGD diagnostic.
Separate source/protocol/results; leaves all Flat clipping experiments untouched.
NOT certified patient-level or end-to-end DP release.
"""
import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path
import numpy as np
import torch
from dp_optimizer_autos import FIXED_HU_STATS, AUTO_S_GAMMA
from scaling_protocol import expanded_partitions
from train_dp_autos import C, DENOMINATOR, DELTA, check_model, make_loss_for_scan, run_steps
from liver_protocol import liver_label_id, binary_labels, ensure_reference
from autos_protocol import freeze_autos_protocol
from liver_metrics import measure, aggregate

N=200
Q=2/N
STEPS=2600
PLANNED_STEPS=7800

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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--scale',type=Path,required=True)
    ap.add_argument('--mode',choices=('dp',),required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError('Refuse to overwrite existing liver experiment')
    if not torch.cuda.is_available():
        raise RuntimeError('A GPU is required for real CT training')
    root=args.root.resolve()
    sys.path.insert(0,str(root/'code_torch21'))
    from common import NUM_CLASSES, ORGANS
    from model_utils import build_network, dice_ce_loss, normalise, predict_logits
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    if NUM_CLASSES != 11 or len(ORGANS) != 10:
        raise ValueError('Expected original ten-organ preprocessing configuration')
    liver_id=liver_label_id(ORGANS)
    torch.set_num_threads(2)
    device=torch.device('cuda')
    original, old_val, test=frozen_partitions(root)
    members, val, paths, hashes=expanded_partitions(root,args.scale.resolve(),original,old_val,test)
    print('Frozen N200 split and input hash checks: PASS; liver label verified against local ORGANS',flush=True)
    reference,_=ensure_reference(root, hashes)
    sigma=float(reference['sigma'])
    epsilon_ref=float(reference['accounted_epsilon'])
    if args.mode=='dp':
        audit=RDPAccountant()
        for _ in range(STEPS):
            audit.step(noise_multiplier=sigma, sample_rate=Q)
        checked=float(audit.get_epsilon(delta=DELTA))
        if abs(checked-epsilon_ref)>1e-7:
            raise ValueError('N200 DP reference accountant mismatch')
    protocol_hash=freeze_autos_protocol(root,hashes,liver_id,sigma,epsilon_ref)

    def load_scan(i):
        with np.load(paths[i],allow_pickle=False) as d:
            ct,lab=d['ct'],d['label']
        if (ct.ndim!=3 or ct.shape!=lab.shape or not np.isfinite(ct).all()
            or lab.dtype.kind not in 'ui' or int(lab.max())>=NUM_CLASSES):
            raise ValueError('Invalid preprocessed CT/label shape, dtype, range')
        return normalise(ct,FIXED_HU_STATS),binary_labels(lab,liver_id)

    scans=[]
    positive_training=0
    for i in members:
        ct,lab=load_scan(i)
        positive_training += int(np.any(lab))
        scans.append(Scan(i,ct,lab,48,-1.0))
    positive_validation=0
    for i in val:
        _,lab=load_scan(i)
        positive_validation += int(np.any(lab))
    if positive_training == 0 or positive_validation == 0:
        raise ValueError('Liver absent from training or validation: do not spend GPU time')
    print(f'Liver positive scans: training={positive_training}/{len(members)}, validation={positive_validation}/{len(val)}',flush=True)
    print('Liver-only patch foreground policy: liver voxels',flush=True)
    torch.manual_seed(0)
    net=build_network(2,8).to(device).float()
    check_model(net)
    opt=torch.optim.SGD(net.parameters(),lr=.01,momentum=.99,nesterov=True,weight_decay=3e-5)
    patch_rng, aug_rng, sample_rng, noise_rng=make_rngs(device)
    loss=make_loss_for_scan(net,scans,48,device,sample_patch,augment,dice_ce_loss,patch_rng,aug_rng)
    acc=RDPAccountant() if sigma>0 else None
    args.output.mkdir(parents=True,exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    print(f'BEGIN LIVER-ONLY AUTO-S DP, gamma={AUTO_S_GAMMA}, steps={STEPS}, N={N}, q={Q}, C={C}, sigma={sigma:.9f}',flush=True)
    curve=[]
    for done in (650,1300,1950,2600):
        run_steps(net,opt,loss,len(scans),650,sigma,sample_rng,
                  noise_rng if sigma else None,acc,
                  planned_steps=PLANNED_STEPS,start_step=done-650,sample_rate=Q)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError('Non-finite model weights; do not release')
        count=sum(t[2] for t in acc.history) if acc is not None else None
        if count is not None and count != done:
            raise RuntimeError('RDP accountant step mismatch')
        epsilon=float(acc.get_epsilon(delta=DELTA)) if acc is not None else None
        if epsilon is not None and epsilon > epsilon_ref + 1e-8:
            raise RuntimeError('Unexpected privacy budget overspend')
        counts=[]
        net.eval()
        with torch.no_grad():
            for i in val:
                ct,lab=load_scan(i)
                logits=predict_logits(net,ct,48,device)
                if logits.shape[0] != 2:
                    raise ValueError('Liver binary model produced wrong output channels')
                pred=logits.argmax(0).numpy()
                counts.append(measure(pred,lab))
        net.train()
        metrics=aggregate(counts)
        record={'steps':done,'reference_epoch':done//26,'accounted_epsilon':epsilon, **metrics}
        curve.append(record)
        print(json.dumps(record),flush=True)
    summary={'scope':'restricted_scan_level_liver_auto_s_not_certified_DP',
             'mode':args.mode,'gradient_transform':'auto_s','gamma':AUTO_S_GAMMA,'n_train':N,'n_validation':len(val),
             'n_train_with_liver':positive_training,'n_validation_with_liver':positive_validation,'steps':STEPS,
             'C':C,'q':Q,'fixed_denominator':DENOMINATOR,'sigma':sigma,
             'delta':DELTA if sigma else None,'accounted_epsilon':epsilon,
             'accounted_steps':count,'protocol_sha256':protocol_hash,
             'n_output_classes':2,'organ':'liver',
             'patch_policy':'liver_binary_foreground_sampling',
             'note':'binary Dice not directly comparable to 10-organ mean Dice',
             'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,**metrics}
    (args.output/'validation_curve.json').write_text(json.dumps(curve,indent=2)+'\n')
    # Full checkpoint is restricted: weights & momentum may embed private info.
    ck={'network_weights':net.state_dict(),'optimizer_state':opt.state_dict(),
        'grad_scaler_state':{},'logging':{},'current_epoch':100,
        'init_args':{'patch':48,'features':8,'norm_stats':dict(FIXED_HU_STATS),
                     'organs':{1:'liver'},'aug':'light','split':'split_n200_v1.json',
                     'binary_liver':True,'original_liver_label':liver_id},
        'trainer_name':'MiniTotalSegTrainer_LiverOnlyAutoSResearch',
        'privacy_accounting':summary}
    outfile=args.output/'checkpoint_ep0100.pth'
    tmp=outfile.with_suffix('.tmp')
    torch.save(ck,tmp)
    os.replace(tmp,outfile)
    (args.output/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('LIVER AUTO-S EXECUTION: PASS (internal research only, not utility certification)',flush=True)

if __name__=='__main__':
    main()
