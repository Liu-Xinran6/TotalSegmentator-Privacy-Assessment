import unittest
from unittest.mock import patch
import torch
import train_dp_batch8 as b
from train_dp import run_steps

class TestBatch8(unittest.TestCase):
    def test_fixed_exposure_and_horizon(self):
        self.assertEqual(b.STEPS * b.DENOMINATOR, 5200)
        self.assertEqual(b.PLANNED_STEPS * b.STEP_SCALE, 7800)
        self.assertEqual(b.Q, 8 / 51)
        self.assertEqual(b.SIGMA, 4.501953125)
        self.assertEqual(b.CHECKPOINT_STEPS[-1], b.STEPS)

    def test_batch8_lr_sampling_and_accounting_arguments(self):
        net = torch.nn.Linear(1,1)
        opt = torch.optim.SGD(net.parameters(), lr=.01)
        accountant = object()
        records = []
        def stub(*args, **kwargs):
            records.append((opt.param_groups[0]['lr'], kwargs))
        with patch('train_dp.sample_poisson',return_value=[] ) as sample, patch('train_dp.private_step',side_effect=stub):
            start = 0
            for end in b.CHECKPOINT_STEPS:
                run_steps(net,opt,None,51,end-start,b.SIGMA,None,None,accountant,
                          planned_steps=b.PLANNED_STEPS,start_step=start,
                          sample_rate=b.Q,expected_batch_size=b.DENOMINATOR,step_scale=b.STEP_SCALE)
                start=end
        self.assertEqual(len(records),650)
        self.assertEqual(sample.call_count,650)
        for call in sample.call_args_list:
            self.assertEqual(call.args[:2],(51,b.Q))
        for t,(lr,kw) in enumerate(records):
            self.assertAlmostEqual(lr,.01*(1-(4*t//26)/300)**.9)
            self.assertEqual(kw['sample_rate'],b.Q)
            self.assertEqual(kw['expected_batch_size'],8)
            self.assertEqual(kw['noise_multiplier'],b.SIGMA)
            self.assertIs(kw['accountant'],accountant)
