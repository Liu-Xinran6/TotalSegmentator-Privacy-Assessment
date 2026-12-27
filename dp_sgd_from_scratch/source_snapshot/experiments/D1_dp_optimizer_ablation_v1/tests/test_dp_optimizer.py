import unittest
import numpy as np
import torch
from dp_optimizer import (sample_poisson, clip_scan_gradient, noisy_average,
                          private_step, FIXED_HU_STATS)

class RecordingAccountant:
    def __init__(self):
        self.calls = []
    def step(self, **kwargs):
        self.calls.append(kwargs)

class TestDPCore(unittest.TestCase):
    def test_joint_clipping(self):
        a, b = clip_scan_gradient([torch.tensor([3.]), torch.tensor([4.])], 1.)
        torch.testing.assert_close(a, torch.tensor([.6]))
        torch.testing.assert_close(b, torch.tensor([.8]))

    def test_small_gradient_unchanged(self):
        g = torch.tensor([.1, .2])
        torch.testing.assert_close(clip_scan_gradient([g], 1.)[0], g)

    def test_per_scan_clipping_not_batch_clipping(self):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.zero_()
        opt = torch.optim.SGD(model.parameters(), lr=1.)
        private_step(model, opt, [0, 1], lambda i: model.weight.sum() * [10., -1.][i],
                     max_grad_norm=1., noise_multiplier=0., expected_batch_size=2.,
                     sample_rate=2/51, generator=None)
        torch.testing.assert_close(model.weight, torch.zeros_like(model.weight))

    def test_poisson_no_duplicates_and_empty_allowed(self):
        rng = np.random.default_rng(123)  # synthetic test only
        sizes = []
        for _ in range(3000):
            idx = sample_poisson(51, 2/51, rng)
            self.assertEqual(len(idx), len(set(idx)))
            sizes.append(len(idx))
        self.assertIn(0, sizes)
        self.assertGreater(max(sizes), 2)
        self.assertLess(abs(np.mean(sizes) - 2.), .15)

    def test_noise_scale_and_fixed_denominator(self):
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        sums = [torch.tensor([2., -4.])]
        actual = noisy_average(sums, 1.5, 2., 2., g1)[0]
        expected = (sums[0] + torch.randn((2,), generator=g2) * 3.) / 2.
        torch.testing.assert_close(actual, expected)

    def test_empty_batch_noise_and_accounting(self):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.zero_()
        opt = torch.optim.SGD(model.parameters(), lr=1.)
        acc = RecordingAccountant()
        def no_loss(i):
            raise AssertionError('empty batch should not load a scan')
        private_step(model, opt, [], no_loss, max_grad_norm=1., noise_multiplier=4.,
                     expected_batch_size=2., sample_rate=2/51,
                     generator=torch.Generator().manual_seed(123), accountant=acc)
        expected = -2 * torch.randn((1, 1), generator=torch.Generator().manual_seed(123))
        torch.testing.assert_close(model.weight, expected)
        self.assertEqual(acc.calls, [{'noise_multiplier': 4., 'sample_rate': 2/51}])

    def test_nonempty_step_accounted_once(self):
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        acc = RecordingAccountant()
        private_step(model, opt, [0, 1, 2], lambda i: model.weight.sum() * (i+1),
                     max_grad_norm=1., noise_multiplier=2., expected_batch_size=2.,
                     sample_rate=2/51, generator=torch.Generator().manual_seed(123),
                     accountant=acc)
        self.assertEqual(len(acc.calls), 1)
        self.assertIsNone(model.weight.grad)

    def test_duplicate_rejected(self):
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        with self.assertRaises(ValueError):
            private_step(model, opt, [0, 0], lambda i: model.weight.sum(),
                         max_grad_norm=1., noise_multiplier=0., expected_batch_size=2.,
                         sample_rate=2/51, generator=None)

    def test_fixed_hu_transform(self):
        s = FIXED_HU_STATS
        x = np.array([-2000., -1024., 488., 2000., 3000.])
        np.testing.assert_allclose((np.clip(x, s['lo'], s['hi'])-s['mean'])/s['std'],
                                   [-1., -1., 0., 1., 1.])

if __name__ == '__main__':
    unittest.main()
