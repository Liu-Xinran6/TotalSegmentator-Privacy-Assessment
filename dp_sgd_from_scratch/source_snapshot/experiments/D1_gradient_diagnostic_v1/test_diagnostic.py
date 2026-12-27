import unittest, math
import torch
from diagnose import batch_metrics, stats
class MetricsTests(unittest.TestCase):
    def test_empty(self): self.assertEqual(batch_metrics([]),(0.,None,[],0))
    def test_clipping(self):
        s,c,n,k=batch_metrics([torch.tensor([3.,4.]),torch.tensor([.3,.4])])
        self.assertAlmostEqual(s,.75,places=6); self.assertAlmostEqual(c,1.,places=6); self.assertEqual(k,1)
    def test_cancel(self):
        s,c,n,k=batch_metrics([torch.tensor([2.,0.]),torch.tensor([-2.,0.])]); self.assertEqual(s,0); self.assertEqual(c,0); self.assertEqual(k,2)
    def test_zero(self): self.assertEqual(batch_metrics([torch.zeros(2)])[:2],(0.,None))
    def test_fixed_denominator(self): self.assertAlmostEqual(batch_metrics([torch.tensor([.4])])[0],.2,places=6)
    def test_nonfinite(self):
        with self.assertRaises(FloatingPointError): batch_metrics([torch.tensor([float('nan')])])
    def test_summary(self): self.assertEqual(stats([0,1,2])['median'],1.)
if __name__=='__main__': unittest.main()
