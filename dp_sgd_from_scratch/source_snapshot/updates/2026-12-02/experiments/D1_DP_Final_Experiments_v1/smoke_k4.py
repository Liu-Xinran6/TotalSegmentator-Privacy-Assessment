"""Allocated-GPU synthetic K4 smoke check; forced batches are not a DP experiment."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from dp_optimizer import FIXED_HU_STATS, private_step
from train_dp import check_model, make_loss_for_scan
from multipatch import mean_scan_loss

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); args=p.parse_args()
    sys.path.insert(0,str(args.root/'code_torch21'))
    from common import NUM_CLASSES
    from model_utils import build_network, dice_ce_loss, normalise
    from train import Scan, sample_patch, augment
    from opacus.accountants import RDPAccountant
    if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable')
    torch.set_num_threads(2); torch.manual_seed(123)
    device=torch.device('cuda'); rng=np.random.default_rng(124)
    scans=[]
    for i in range(2):
        ct=rng.uniform(-1024,2000,size=(48,48,56)).astype(np.float32)
        lab=np.zeros(ct.shape,dtype=np.uint8); lab[6:30,8:30,8:32]=i+1
        scans.append(Scan(str(i),normalise(ct,FIXED_HU_STATS),lab,48,-1.0))
    net=build_network(NUM_CLASSES,8).to(device).float(); check_model(net)
    opt=torch.optim.SGD(net.parameters(),lr=.01,momentum=.99,nesterov=True,weight_decay=3e-5)
    loss=mean_scan_loss(make_loss_for_scan(net,scans,48,device,sample_patch,augment,dice_ce_loss,np.random.default_rng(125),np.random.default_rng(126)))
    acc=RDPAccountant(); gen=torch.Generator(device=device).manual_seed(127)
    torch.cuda.reset_peak_memory_stats(); before=[p.detach().clone() for p in net.parameters()]
    for batch in ([0,1],[]):
        private_step(net,opt,batch,loss,max_grad_norm=.25,noise_multiplier=.885009765625,expected_batch_size=2.,sample_rate=.01,generator=gen,accountant=acc)
    if sum(t[2] for t in acc.history)!=2 or not all(torch.isfinite(p).all() for p in net.parameters()) or not any(not torch.equal(a,b) for a,b in zip(before,net.parameters())):
        raise RuntimeError('Synthetic K4 update failed')
    print(f'K4 synthetic forced nonempty/empty updates: 2; accounted steps: 2; peak allocated MiB: {torch.cuda.max_memory_allocated()/2**20:.2f}')
    print('K4 SYNTHETIC GPU: PASS (forced batches, not a privacy-budget experiment)')
if __name__=='__main__': main()
