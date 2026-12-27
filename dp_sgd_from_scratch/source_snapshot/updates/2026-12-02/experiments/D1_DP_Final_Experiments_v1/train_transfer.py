"""Fixed-step public liver pretraining and head-only DP/non-DP adaptation.
All outputs restricted; scan-level per-run accounting only, not a release guarantee.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS, private_step
from train_dp import check_model, make_loss_for_scan, run_steps
from train_liver import frozen_partitions, make_rngs
from scaling_protocol import expanded_partitions, sha
from liver_protocol import ensure_reference, liver_label_id, binary_labels
from liver_metrics import measure, aggregate

STEPS=2600; HORIZON=7800; C=1.; Q=.01; DELTA=1e-5

def freeze_head(net):
    # PlainConvUNet decoder's last segmentation layer is the full-resolution head.
    head=net.decoder.seg_layers[-1]
    if not isinstance(head,torch.nn.Conv3d) or head.out_channels!=2 or tuple(head.kernel_size)!=(1,1,1):
        raise ValueError('Unexpected final segmentation head')
    for p in net.parameters(): p.requires_grad_(False)
    for p in head.parameters(): p.requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    if not params or {id(p) for p in params}!={id(p) for p in head.parameters()}: raise ValueError('Freeze failed')
    return head,params

def validate_head(net,head,params,device):
    # Synthetic forward/backward before touching private gradients; ensure active head.
    x=torch.zeros((1,1,48,48,48),device=device)
    calls=[]
    hook=head.register_forward_hook(lambda m,i,o: calls.append(o.shape))
    try:
        y=net(x)
        grads=torch.autograd.grad(y.sum(),params,allow_unused=True)
        if len(calls)!=1 or tuple(y.shape)!=(1,2,48,48,48) or any(g is None for g in grads): raise RuntimeError('Inactive head')
    finally: hook.remove()

def validate_public_protocol(protocol,excluded,ref_hash,liver):
    train,val=protocol['train'],protocol['validation']
    import re
    ids=train+val
    if (len(train)!=96 or len(val)!=12 or len(set(ids))!=108 or set(ids)&set(excluded)
        or not all(isinstance(i,str) and re.fullmatch(r's[0-9]+',i) for i in ids)
        or set(protocol['sha256'])!=set(ids) or protocol['parent_reference_sha256']!=ref_hash or protocol['liver_id']!=liver):
        raise ValueError('Public split verification failed')
    return train,val

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--scale',type=Path,required=True)
    ap.add_argument('--mode',choices=['pretrain','public_only','control','dp'],required=True)
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--pretrained',type=Path)
    a=ap.parse_args(); os.umask(0o077); root=a.root.resolve(); scale=a.scale.resolve()
    if a.output.exists(): raise FileExistsError('Refuse to overwrite results')
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    sys.path.insert(0,str(root/'code_torch21'))
    from common import ORGANS, NUM_CLASSES
    from model_utils import build_network, dice_ce_loss, normalise, predict_logits
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    torch.set_num_threads(2); device=torch.device('cuda')
    original,val,test=frozen_partitions(root)
    members,val,private_paths,hashes=expanded_partitions(root,scale,original,val,test)
    reference,ref_hash=ensure_reference(root,hashes); liver=liver_label_id(ORGANS)
    public_dir=scale/'preprocessed/public_liver_transfer_v1'; pp=public_dir/'protocol.json'
    protocol=json.loads(pp.read_text()); public_train,public_val=validate_public_protocol(protocol,members+val+test,ref_hash,liver)
    public_paths={i:public_dir/(i+'.npz') for i in public_train+public_val}
    if any(sha(p)!=protocol['sha256'][i] for i,p in public_paths.items()): raise ValueError('Public NPZ hash mismatch')
    pub_hash=sha(pp)
    def load_scan(i,paths):
        with np.load(paths[i],allow_pickle=False) as d: ct,lab=d['ct'],d['label']
        if ct.ndim!=3 or ct.shape!=lab.shape or not np.isfinite(ct).all() or lab.dtype.kind not in 'ui' or lab.size==0 or lab.max()>=NUM_CLASSES or lab.min()<0:
            raise ValueError('Invalid scan arrays')
        return normalise(ct,FIXED_HU_STATS),binary_labels(lab,liver)
    torch.manual_seed(0); net=build_network(2,8).to(device).float(); check_model(net)
    parent_ck_hash=None
    if a.mode!='pretrain':
        if a.pretrained is None: raise ValueError('Public checkpoint required')
        parent_ck_hash=sha(a.pretrained)
        ck=torch.load(a.pretrained,map_location='cpu',weights_only=True)
        if ck['public_protocol_sha256']!=pub_hash or ck['mode']!='pretrain': raise ValueError('Wrong public checkpoint')
        net.load_state_dict(ck['network_weights'],strict=True)
    if a.mode in ('control','dp'):
        head,params=freeze_head(net); validate_head(net,head,params,device)
    else: params=list(net.parameters())
    dims=sum(p.numel() for p in params); total=sum(p.numel() for p in net.parameters())
    q=2/96 if a.mode=='pretrain' else Q
    sigma=float(reference['sigma']) if a.mode=='dp' else 0.
    epsilon_ref=float(reference['accounted_epsilon']) if sigma else None
    if sigma:
        audit=RDPAccountant()
        for _ in range(STEPS): audit.step(noise_multiplier=sigma,sample_rate=q)
        if abs(audit.get_epsilon(delta=DELTA)-epsilon_ref)>1e-7: raise ValueError('Reference accounting mismatch')
    def evaluate(ids,paths):
        counts=[]
        with torch.no_grad():
            for i in ids:
                ct,lab=load_scan(i,paths)
                pred=predict_logits(net,ct,48,device).argmax(0).numpy()
                counts.append(measure(pred,lab))
        return aggregate(counts)
    a.output.mkdir(parents=True,exist_ok=False)
    summary=dict(scope='restricted_internal_public_transfer_simulation_not_certified_DP',mode=a.mode,
        public_protocol_sha256=pub_hash,public_checkpoint_sha256=parent_ck_hash,reference_protocol_sha256=ref_hash,
        trainable_parameters=dims,total_parameters=total,n_output_classes=2,patch=48,patches_per_scan=1,
        n_train=96 if a.mode=='pretrain' else (0 if a.mode=='public_only' else 200),
        C=C if a.mode!='public_only' else None,q=q if a.mode!='public_only' else None,
        sigma=sigma,delta=DELTA if sigma else None,planned_lr_horizon_steps=HORIZON,
        optimizer='SGD momentum .99 Nesterov weight_decay 3e-5',initial_lr=.01,
        steps=0 if a.mode=='public_only' else STEPS,
        note='Same public initialization for both FT arms; fresh optimizer; scan-disjoint only; no joint release claim')
    curve=[]
    if a.mode=='public_only':
        curve.append(dict(steps=0,accounted_epsilon=None,**evaluate(val,private_paths)))
    else:
        ids,paths,vids,vpaths=(public_train,public_paths,public_val,public_paths) if a.mode=='pretrain' else (members,private_paths,val,private_paths)
        scans=[Scan(i,*load_scan(i,paths),48,-1.) for i in ids]
        opt=torch.optim.SGD(params,lr=.01,momentum=.99,nesterov=True,weight_decay=3e-5)
        patch_rng,aug_rng,sample_rng,noise_rng=make_rngs(device)
        loss=make_loss_for_scan(net,scans,48,device,sample_patch,augment,dice_ce_loss,patch_rng,aug_rng)
        acc=RDPAccountant() if sigma else None
        frozen={n:p.detach().clone() for n,p in net.named_parameters() if not p.requires_grad}
        for done in (650,1300,1950,2600):
            run_steps(net,opt,loss,len(scans),650,sigma,sample_rng,noise_rng if sigma else None,acc,
                      planned_steps=HORIZON,start_step=done-650,sample_rate=q,max_grad_norm=C)
            if not all(torch.isfinite(p).all() for p in net.parameters()): raise FloatingPointError('Nonfinite weights')
            if any(not torch.equal(p,frozen[n]) for n,p in net.named_parameters() if n in frozen): raise RuntimeError('Frozen weights changed')
            eps=float(acc.get_epsilon(delta=DELTA)) if acc else None
            count=sum(t[2] for t in acc.history) if acc else None
            if sigma and (count!=done or not np.isfinite(eps) or eps>epsilon_ref+1e-7): raise RuntimeError('Accounting mismatch')
            curve.append(dict(steps=done,accounted_steps=count,accounted_epsilon=eps,**evaluate(vids,vpaths)))
        # Save only weights, not private gradients or RNG state. Still restricted.
        torch.save(dict(network_weights=net.state_dict(),public_protocol_sha256=pub_hash,mode=a.mode),a.output/'weights.pth')
    summary.update(curve[-1]); (a.output/'validation_curve.json').write_text(json.dumps(curve,indent=2)+'\n')
    (a.output/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'{a.mode}: EXECUTION PASS (metrics restricted; no utility certification)',flush=True)

if __name__=='__main__': main()
