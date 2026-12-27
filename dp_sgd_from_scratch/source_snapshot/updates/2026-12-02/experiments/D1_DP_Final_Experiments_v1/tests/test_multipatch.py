import unittest, tempfile, json
from pathlib import Path
import torch
from multipatch import mean_scan_loss
from dp_optimizer import private_step
from multipatch_protocol import freeze_multipatch_protocol
from scaling_protocol import sha

class MultiPatchTests(unittest.TestCase):
    def test_k1_exact_compatibility(self):
        x=torch.tensor(2.,requires_grad=True)
        self.assertIs(mean_scan_loss(lambda i:x,1)(0),x)
    def test_mean_gradient_matches_arithmetic(self):
        x=torch.tensor([2.,3.],requires_grad=True); vals=iter([1.,2.,3.,8.]); ids=[]
        def patch(i):
            ids.append(i); return x.square().sum()*next(vals)
        loss=mean_scan_loss(patch)(7)
        torch.testing.assert_close(torch.autograd.grad(loss,x)[0],2*x.detach()*3.5)
        self.assertEqual(ids,[7]*4)
    def test_mean_before_clipping_not_patch_clipping(self):
        m=torch.nn.Linear(1,1,bias=False); m.weight.data.zero_(); coeff=iter([10.,-1.,-1.,-1.])
        opt=torch.optim.SGD(m.parameters(),lr=1.)
        private_step(m,opt,[0],mean_scan_loss(lambda i:m.weight.sum()*next(coeff)),
            max_grad_norm=1.,noise_multiplier=0.,expected_batch_size=2.,sample_rate=.01,generator=None)
        torch.testing.assert_close(m.weight,torch.tensor([[-.5]]))
    def test_one_accountant_step_and_fixed_noise(self):
        m=torch.nn.Linear(1,1,bias=False); m.weight.data.zero_(); ids=[]; calls=[]
        class Acc:
            def step(self,**kw): calls.append(kw)
        def patch(i): ids.append(i); return m.weight.sum()*3.
        opt=torch.optim.SGD(m.parameters(),lr=1.)
        private_step(m,opt,[0,1],mean_scan_loss(patch),max_grad_norm=1.,noise_multiplier=.885,
            expected_batch_size=2.,sample_rate=.01,generator=torch.Generator().manual_seed(8),accountant=Acc())
        expected=-(2+.885*torch.randn((1,1),generator=torch.Generator().manual_seed(8)))/2
        torch.testing.assert_close(m.weight,expected)
        self.assertEqual(ids,[0]*4+[1]*4); self.assertEqual(calls,[dict(noise_multiplier=.885,sample_rate=.01)])
    def test_empty_batch_no_patches(self):
        m=torch.nn.Linear(1,1,bias=False); opt=torch.optim.SGD(m.parameters(),lr=1.); calls=[]
        class Acc:
            def step(self,**kw): calls.append(kw)
        def fail(i): self.fail('unexpected patch')
        private_step(m,opt,[],mean_scan_loss(fail),max_grad_norm=1.,noise_multiplier=.885,
            expected_batch_size=2.,sample_rate=.01,generator=torch.Generator().manual_seed(8),accountant=Acc())
        self.assertEqual(len(calls),1)
    def test_separate_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/'dataset_scaling_v1/protocols'; p.mkdir(parents=True)
            parent=p/'training_n200_fixed_steps_v1.json'; parent.write_text('{}'); old=sha(parent)
            a=freeze_multipatch_protocol(root,old); self.assertEqual(a,freeze_multipatch_protocol(root,old))
            self.assertEqual(sha(parent),old)
            spec=p/'training_n200_k4_fixed_steps_v1.json'; obj=json.loads(spec.read_text()); obj['patches_per_scan']=8; spec.write_text(json.dumps(obj))
            with self.assertRaises(ValueError): freeze_multipatch_protocol(root,old)
    def test_invalid_k(self):
        for k in [0,-1,1.5,True]:
            with self.assertRaises(ValueError): mean_scan_loss(lambda i:None,k)
