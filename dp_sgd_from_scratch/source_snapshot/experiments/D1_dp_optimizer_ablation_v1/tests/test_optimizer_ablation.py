import ast
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from train_dp_pilot import CONFIGS, make_optimizer
from train_dp import run_steps

class OptimizerAblationTests(unittest.TestCase):
    def test_optimizer_configs(self):
        model = torch.nn.Linear(1, 1)
        for variant, expected in {'low_lr': (.001,.99), 'low_momentum':(.01,.9)}.items():
            group = make_optimizer(model, variant).param_groups[0]
            self.assertEqual((group['lr'],group['momentum']), expected)
            self.assertTrue(group['nesterov'])

    def test_lr_schedule_respects_variant(self):
        model = torch.nn.Linear(1,1)
        for variant, (lr, _) in CONFIGS.items():
            opt = make_optimizer(model, variant)
            lrs = []
            with patch('train_dp.sample_poisson', return_value=[]), patch('train_dp.private_step', side_effect=lambda *a, **k: lrs.append(opt.param_groups[0]['lr'])):
                run_steps(model, opt, None, 51, 650, 0, None, None, None, lr=lr, planned_steps=7800, start_step=650)
            self.assertAlmostEqual(lrs[0], lr*(1-25/300)**.9)
            self.assertEqual(len(lrs),650)

    def test_trainer_passes_lr_to_schedule(self):
        tree = ast.parse((Path(__file__).resolve().parents[1]/'train_dp_pilot.py').read_text())
        calls = [x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='run_steps']
        self.assertEqual(len(calls),1)
        kw = {x.arg:x.value for x in calls[0].keywords}
        self.assertEqual(ast.unparse(kw['lr']), 'lr')
