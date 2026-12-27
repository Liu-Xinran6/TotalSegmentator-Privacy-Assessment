"""Restricted internal diagnostic only. No optimizer update, no DP guarantee."""
import argparse, json, os, sys, math
from pathlib import Path
import numpy as np
import torch

def norm(g):
    return float(torch.linalg.vector_norm(g.double()))

def batch_metrics(vectors, c=1., denom=2.):
    if not vectors:
        return 0., None, [], 0
    norms = [norm(g) for g in vectors]
    if not all(math.isfinite(x) for x in norms):
        raise FloatingPointError('nonfinite gradient')
    clipped = [g * min(1., c/max(n,1e-30)) for g,n in zip(vectors,norms)]
    total = torch.stack(clipped).sum(0)
    s = norm(total)
    sum_norms = sum(min(n,c) for n in norms)
    return s/denom, s/sum_norms if sum_norms else None, norms, sum(n>c for n in norms)

def stats(xs):
    if not xs: return None
    a=np.asarray(xs,dtype=float)
    if not np.isfinite(a).all(): raise ValueError('nonfinite metric')
    return dict(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.quantile(a,.9)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--scale',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); os.umask(0o077)
    if a.output.exists(): raise FileExistsError('refuse to overwrite')
    root=a.root.resolve(); w=root/'dataset_scaling_v1'; p=w/'protocols'
    sys.path.insert(0,str(w/'code/D1_dp_multipatch_v1'))
    from train_dp_multipatch import frozen_partitions
    from scaling_protocol import expanded_partitions, sha
    from train_dp import make_loss_for_scan, check_model
    from multipatch import mean_scan_loss
    from dp_optimizer import FIXED_HU_STATS, sample_poisson
    sys.path.insert(0,str(root/'code_torch21'))
    from common import NUM_CLASSES
    from model_utils import build_network, dice_ce_loss, normalise
    from train import Scan, sample_patch, augment
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(2); device=torch.device('cuda')
    parent='2ccc110c27f0d28aee65a3c04b433dd8e3db4d01aba5d6184c09088e57b4d44c'
    child='265233a18e2ae3cd3a01a464d549762c6fa70eeed4a9b2c2b2eafeabc54bf7f6'
    pf=p/'training_n200_fixed_steps_v1.json'; cf=p/'training_n200_k4_fixed_steps_v1.json'
    if sha(pf)!=parent or sha(cf)!=child: raise ValueError('frozen protocol mismatch')
    original,val,test=frozen_partitions(root)
    members,val,paths,hashes=expanded_partitions(root,a.scale.resolve(),original,val,test)
    protocol=json.loads(pf.read_text())
    if hashes!=protocol['input_sha256'] or sha(p/'split_n200_v1.json')!=protocol['split_sha256']:
        raise ValueError('frozen dataset mismatch')
    q=.01; c=1.; denom=2.; sigma=.885009765625
    if any(protocol[k]!=v for k,v in [('q',q),('C',c),('denominator',denom),('sigma',sigma)]):
        raise ValueError('configuration mismatch')
    scans=[]
    for i in members:
        with np.load(paths[i],allow_pickle=False) as d: ct,lab=d['ct'],d['label']
        if ct.ndim!=3 or ct.shape!=lab.shape or not np.isfinite(ct).all() or lab.dtype.kind not in 'ui' or lab.min()<0 or lab.max()>=NUM_CLASSES: raise ValueError('invalid scan')
        scans.append(Scan(i,normalise(ct,FIXED_HU_STATS),lab,48,-1.))
    # Fixed diagnostic seeds only. No update/accountant, not an actual DP run.
    batches=[sample_poisson(len(scans),q,rng) for rng in [np.random.default_rng(np.random.SeedSequence([20261118,b])) for b in range(64)]]
    a.output.mkdir(parents=True,exist_ok=False)
    print('Frozen dataset and protocols: PASS',flush=True)
    results=[]; noise_std=sigma*c/denom
    for snapshot in ('initial','k4_control_final','k4_dp_final'):
        torch.manual_seed(0)
        net=build_network(NUM_CLASSES,8).to(device).float(); check_model(net); net.train()
        checkpoint_hash=None
        if snapshot!='initial':
            mode='control' if snapshot=='k4_control_final' else 'dp'
            path=w/'results'/f'dp_scale200_k4_{mode}_v1'/'checkpoint_ep0100.pth'
            checkpoint_hash=sha(path)
            ck=torch.load(path,map_location='cpu',weights_only=False)
            s=ck['privacy_accounting']
            if s['protocol_sha256']!=child or s['mode']!=mode or s['steps']!=2600 or s['patches_per_scan']!=4: raise ValueError('checkpoint mismatch')
            net.load_state_dict(ck['network_weights']); del ck
        params=[v for v in net.parameters() if v.requires_grad]
        before=[v.detach().clone() for v in net.parameters()]
        dimension=sum(v.numel() for v in params); noise_rms=noise_std*math.sqrt(dimension)
        for k in (1,4):
            raw=[]; signals=[]; coherences=[]; fg=[]; clipped_count=0; seen=0
            def tracked_patch(*args,**kwargs):
                x,y=sample_patch(*args,**kwargs)
                fg.append(float(np.count_nonzero(y)/y.size))
                return x,y
            for b,idx in enumerate(batches):
                vectors=[]
                for pos,i in enumerate(idx):
                    # Common random numbers: K1 uses the first patch of the K4 sequence.
                    patch=np.random.default_rng(np.random.SeedSequence([101,b,pos]))
                    aug=np.random.default_rng(np.random.SeedSequence([102,b,pos]))
                    torch.manual_seed(100000+b*1000+pos)
                    one=make_loss_for_scan(net,scans,48,device,tracked_patch,augment,dice_ce_loss,patch,aug)
                    loss=mean_scan_loss(one,k)(i)
                    g=torch.autograd.grad(loss,params,allow_unused=True)
                    v=torch.cat([(x.detach() if x is not None else torch.zeros_like(t)).reshape(-1) for t,x in zip(params,g)])
                    vectors.append(v); del loss,g
                signal,coherence,norms,nclip=batch_metrics(vectors,c,denom)
                if signal>len(idx)*c/denom+1e-5: raise ValueError('clip bound exceeded')
                signals.append(signal); raw.extend(norms); clipped_count+=nclip; seen+=len(idx)
                if coherence is not None: coherences.append(coherence)
            if seen==0: raise ValueError('all batches empty')
            results.append(dict(snapshot=snapshot,k=k,checkpoint_sha256=checkpoint_hash,trainable_dimensions=dimension,
                batches=len(batches),empty_batches=sum(not x for x in batches),scan_contributions=seen,
                raw_gradient_norm=stats(raw),clipping_fraction=clipped_count/seen,
                coherence_nonzero_batches=stats(coherences),clipped_signal_norm_all_batches=stats(signals),
                full_vector_rms_snr_all_batches=stats([x/noise_rms for x in signals]),
                directional_snr_all_batches=stats([x/noise_std for x in signals]),
                patch_foreground_fraction_before_augmentation=stats(fg),noise_std=noise_std,noise_rms=noise_rms))
            if not all(torch.equal(x,y) for x,y in zip(before,net.parameters())): raise RuntimeError('model changed')
            print(f'{snapshot} K={k}: diagnostic execution PASS',flush=True)
        del net,params,before
    report=dict(scope='RESTRICTED_INTERNAL_NON_DP_DIAGNOSTIC_DO_NOT_RELEASE', optimizer_updates=0, accountant_updates=0,
                n_train=200, q=q, C=c, denominator=denom, sigma=sigma, parent_protocol_sha256=parent, child_protocol_sha256=child, results=results)
    dest=a.output/'restricted_metrics.json'; dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); dest.chmod(0o600)
    print('GRADIENT DIAGNOSTIC: PASS (execution only; restricted metrics retained on HPC)',flush=True)

if __name__=='__main__': main()
