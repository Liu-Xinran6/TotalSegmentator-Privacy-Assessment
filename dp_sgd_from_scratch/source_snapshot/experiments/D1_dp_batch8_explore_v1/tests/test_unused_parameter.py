import unittest
import torch
from dp_optimizer import private_step

class TestUnusedParameter(unittest.TestCase):
    def test_unused_parameter_zero_before_clipping_and_noised(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.used = torch.nn.Parameter(torch.zeros(1))
                self.unused = torch.nn.Parameter(torch.zeros(1))
        class Accountant:
            def step(self, **kw):
                self.called = kw
        net = Model()
        opt = torch.optim.SGD(net.parameters(), lr=1)
        acc = Accountant()
        gen = torch.Generator().manual_seed(7)
        ref = torch.Generator().manual_seed(7)
        private_step(net, opt, [0], lambda _: 10*net.used.sum(),
                     max_grad_norm=1., noise_multiplier=2., expected_batch_size=2.,
                     sample_rate=2/51, generator=gen, accountant=acc)
        torch.testing.assert_close(net.used, -(1+2*torch.randn(1,generator=ref))/2)
        torch.testing.assert_close(net.unused, -torch.randn(1,generator=ref))
        self.assertEqual(acc.called, {'noise_multiplier':2., 'sample_rate':2/51})
