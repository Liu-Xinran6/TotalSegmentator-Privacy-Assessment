"""Synthetic-only gradient scale diagnostic and B8 smoke test; no real records accessed."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS
from train_dp import check_model, make_loss_for_scan, run_steps
from train_dp_batch8 import Q, DENOMINATOR, SIGMA, DELTA, PLANNED_STEPS, STEP_SCALE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.root.resolve()/'code_torch21'))
    from common import NUM_CLASSES
    from model_utils import build_network, normalise, dice_ce_loss
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    if not torch.cuda.is_available():
        raise RuntimeError('Allocated GPU required')
    torch.set_num_threads(2)
    device=torch.device('cuda')
    torch.manual_seed(102)
    rng=np.random.default_rng(107)
    shape=(48,48,56)
    scans=[]
    for i in range(51):
        ct=rng.uniform(-1024,2000,size=shape).astype(np.float32)
        label=np.zeros(shape,dtype=np.uint8)
        label[12:30,12:30,12:30]=1+i%(NUM_CLASSES-1)
        scans.append(Scan(str(i),normalise(ct,FIXED_HU_STATS),label,48,-1.0))
    net=build_network(NUM_CLASSES,8).to(device).float()
    check_model(net)
    loss=make_loss_for_scan(net,scans,48,device,sample_patch,augment,dice_ce_loss,np.random.default_rng(103),np.random.default_rng(104))
    params=[x for x in net.parameters() if x.requires_grad]
    n=sum(x.numel() for x in params)
    raw=torch.autograd.grad(loss(0),params,allow_unused=True)
    norm=sum(float(g.detach().double().square().sum()) for g in raw if g is not None)**.5
    assert np.isfinite(norm)
    print('SYNTHETIC ONLY: trainable parameters:',n,flush=True)
    print('One synthetic scan raw gradient L2:',norm,flush=True)
    print('Clip bound: 1.0; B8 noise vector RMS L2:',n**.5*SIGMA/DENOMINATOR,flush=True)
    del raw
    opt=torch.optim.SGD(net.parameters(),lr=.01,momentum=.99,nesterov=True,weight_decay=3e-5)
    acc=RDPAccountant()
    torch.cuda.reset_peak_memory_stats()
    run_steps(net,opt,loss,len(scans),4,SIGMA,np.random.default_rng(105),torch.Generator(device=device).manual_seed(106),acc,planned_steps=PLANNED_STEPS,sample_rate=Q,expected_batch_size=DENOMINATOR,step_scale=STEP_SCALE)
    assert sum(t[2] for t in acc.history)==4
    assert all(torch.isfinite(p).all() for p in net.parameters())
    print('Accounted steps:',sum(t[2] for t in acc.history))
    print('Synthetic epsilon:',acc.get_epsilon(delta=DELTA))
    print('Peak allocated MiB:',torch.cuda.max_memory_allocated()/2**20)
    print('BATCH8 SYNTHETIC SMOKE: PASS')

if __name__=='__main__':
    main()
