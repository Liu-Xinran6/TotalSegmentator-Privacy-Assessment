import unittest
from unittest.mock import patch
import torch
from train_dp import run_steps

class ScheduleTests(unittest.TestCase):
    def test_segmented_lr_schedule(self):
        model = torch.nn.Linear(1,1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        lrs = []
        with patch('train_dp.sample_poisson',return_value=[]), patch('train_dp.private_step',side_effect=lambda *a,**k: lrs.append(opt.param_groups[0]['lr'])):
            run_steps(model,opt,None,51,2600,0,None,None,None,planned_steps=7800)
            uninterrupted = lrs.copy(); lrs.clear()
            for start in range(0,2600,650):
                run_steps(model,opt,None,51,650,0,None,None,None,planned_steps=7800,start_step=start)
        self.assertEqual(lrs,uninterrupted)
        self.assertAlmostEqual(lrs[650], .01*(1-25/300)**.9)
        self.assertEqual(len(lrs),2600)

    def test_schedule_rejects_overrun(self):
        model = torch.nn.Linear(1,1)
        opt = torch.optim.SGD(model.parameters(),lr=.01)
        with self.assertRaises(ValueError):
            run_steps(model,opt,None,51,650,0,None,None,None,planned_steps=7800,start_step=7500)
