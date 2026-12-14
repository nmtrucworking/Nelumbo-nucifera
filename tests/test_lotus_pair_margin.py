import unittest
import torch
from torch.nn import functional as F
from scripts.lotus_pair_margin import PairMarginBCE


class PairMarginTests(unittest.TestCase):
    def test_zero_weight_is_native_bce(self):
        z=torch.randn(2,8,3,requires_grad=True);t=torch.rand_like(z)
        self.assertTrue(torch.equal(PairMarginBCE(weight=0)(z,t),F.binary_cross_entropy_with_logits(z,t,reduction='none')))

    def test_background_and_overripe_unchanged(self):
        z=torch.randn(2,8,3);t=torch.zeros_like(z);t[...,2]=.4
        self.assertTrue(torch.equal(PairMarginBCE()(z,t),F.binary_cross_entropy_with_logits(z,t,reduction='none')))

    def test_aux_gradient_separates_both_class_directions(self):
        for cid in (0,1):
            z=torch.zeros(1,1,3,requires_grad=True);t=torch.zeros_like(z);t[...,cid]=.7
            aux=PairMarginBCE()(z,t)-F.binary_cross_entropy_with_logits(z,t,reduction='none')
            aux.sum().backward()
            self.assertLess(z.grad[...,cid].item(),0)
            self.assertGreater(z.grad[...,1-cid].item(),0)
            self.assertEqual(z.grad[...,2].item(),0)

    def test_stable_for_extreme_logits(self):
        z=torch.tensor([[[10000.,-10000.,0.]]],requires_grad=True);t=torch.tensor([[[0.,1.,0.]]])
        loss=PairMarginBCE()(z,t).sum();loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(z.grad).all())
