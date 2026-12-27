"""Synthetic, record-free tests of scan-level Auto-S mechanism."""
import math
import unittest
import torch
from dp_optimizer_autos import AUTO_S_GAMMA, auto_s_scan_gradient, noisy_average, private_step

class FakeAccountant:
    def __init__(self): self.records=[]
    def step(self,**kwargs): self.records.append(kwargs)

class AutoSTests(unittest.TestCase):
    def test_gamma_fixed(self):
        self.assertEqual(AUTO_S_GAMMA, 0.01)
    def test_joint_bound(self):
        for n in (0.0, .01, .094, .5, 1.7, 10.0):
            g1=torch.tensor([n*.6],dtype=torch.float64)
            g2=torch.tensor([n*.8],dtype=torch.float64)
            transformed=auto_s_scan_gradient([g1,g2],1.0)
            newnorm=math.hypot(*(float(x.norm()) for x in transformed))
            self.assertLessEqual(newnorm,1.0+1e-12)
            self.assertAlmostEqual(newnorm,n/(n+.01) if n else 0,places=10)
    def test_zero_and_nonfinite(self):
        self.assertTrue(torch.equal(auto_s_scan_gradient([torch.zeros(3)],1.)[0],torch.zeros(3)))
        for bad in (torch.tensor([float('nan')]),torch.tensor([float('inf')])):
            with self.assertRaises(FloatingPointError): auto_s_scan_gradient([bad],1.)
        with self.assertRaises(ValueError): auto_s_scan_gradient([torch.ones(2)],1.,gamma=0)
    def test_noisy_average_fixed_denominator(self):
        s=[torch.tensor([2.,-2.])]
        got=noisy_average(s,1.,0.,2.,None)
        self.assertTrue(torch.allclose(got[0],torch.tensor([1.,-1.])))
    def test_empty_batch_noise_and_accountant(self):
        mod=torch.nn.Linear(2,1,bias=False)
        opt=torch.optim.SGD(mod.parameters(),lr=.01)
        acc=FakeAccountant()
        original=mod.weight.detach().clone()
        g=torch.Generator().manual_seed(7)  # synthetic only
        private_step(mod,opt,[],lambda _: (_ for _ in ()).throw(AssertionError('Unexpected data access')),
                     max_grad_norm=1.,noise_multiplier=.885,expected_batch_size=2.,
                     sample_rate=.01,generator=g,accountant=acc)
        self.assertFalse(torch.equal(mod.weight.detach(),original))
        self.assertEqual(len(acc.records),1)
    def test_actual_synthetic_record_bounded(self):
        model=torch.nn.Linear(1,1,bias=False)
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        acc=FakeAccountant()
        sample=torch.tensor([[1.0]])
        def loss(_): return model(sample).square().sum()
        private_step(model,opt,[0],loss,max_grad_norm=1.,noise_multiplier=.885,
                     expected_batch_size=2.,sample_rate=.01,
                     generator=torch.Generator().manual_seed(2),accountant=acc)
        self.assertEqual(len(acc.records),1)
        self.assertTrue(torch.isfinite(model.weight).all())

if __name__=='__main__': unittest.main()
