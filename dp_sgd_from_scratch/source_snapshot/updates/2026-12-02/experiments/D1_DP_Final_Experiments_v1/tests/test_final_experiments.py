import unittest
from unittest.mock import patch
import torch
from train_dp import run_steps
from dp_optimizer import private_step, noisy_average
from train_transfer import freeze_head, validate_public_protocol
from prepare_public import select_order

class NewTests(unittest.TestCase):
    def test_explicit_clip_forwarding(self):
        net=torch.nn.Linear(1,1); opt=torch.optim.SGD(net.parameters(),lr=.01)
        with patch('train_dp.sample_poisson',return_value=[]), patch('train_dp.private_step') as step:
            run_steps(net,opt,None,200,1,.885,None,None,None,sample_rate=.01,max_grad_norm=.25)
        self.assertEqual(step.call_args.kwargs['max_grad_norm'],.25)
        self.assertEqual(step.call_args.kwargs['expected_batch_size'],2.)
    def test_freeze_last_head(self):
        net=torch.nn.Module(); net.encoder=torch.nn.Conv3d(1,8,3)
        net.decoder=torch.nn.Module(); net.decoder.seg_layers=torch.nn.ModuleList([torch.nn.Conv3d(16,2,1),torch.nn.Conv3d(8,2,1)])
        head,params=freeze_head(net)
        self.assertIs(head,net.decoder.seg_layers[-1]); self.assertEqual(sum(p.numel() for p in params),18)
        self.assertFalse(any(p.requires_grad for p in net.encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in net.decoder.seg_layers[0].parameters()))
    def test_noise_scales_with_clip(self):
        sums=[torch.zeros(128)]
        a=noisy_average(sums,1.,.885,2.,torch.Generator().manual_seed(7))[0]
        b=noisy_average(sums,.25,.885,2.,torch.Generator().manual_seed(7))[0]
        torch.testing.assert_close(b,a*.25)
    def test_only_head_updated(self):
        net=torch.nn.Module(); net.encoder=torch.nn.Conv3d(1,8,1)
        net.decoder=torch.nn.Module(); net.decoder.seg_layers=torch.nn.ModuleList([torch.nn.Conv3d(8,2,1)])
        head,params=freeze_head(net); opt=torch.optim.SGD(params,lr=.01)
        before=[p.detach().clone() for p in net.encoder.parameters()]
        old=[p.detach().clone() for p in params]
        x=torch.ones((1,1,2,2,2))
        private_step(net,opt,[0],lambda i: head(net.encoder(x)).square().mean(),max_grad_norm=1.,noise_multiplier=0.,expected_batch_size=2.,sample_rate=.01,generator=None)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,net.encoder.parameters())))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old,params)))
    def test_public_disjoint(self):
        rows=[dict(image_id='s1',split='train'),dict(image_id='s2',split='train'),dict(image_id='s3',split='test')]
        self.assertEqual(select_order(rows,{'s1','s2','s3'},{'s1'}),['s2'])
        ids=['s'+str(i) for i in range(108)]
        p=dict(train=ids[:96],validation=ids[96:],sha256=dict.fromkeys(ids,'hash'),parent_reference_sha256='ref',liver_id=1)
        self.assertEqual(validate_public_protocol(p,{'s999'},'ref',1),(ids[:96],ids[96:]))
        with self.assertRaises(ValueError): validate_public_protocol(p,{'s1'},'ref',1)
if __name__=='__main__': unittest.main()
