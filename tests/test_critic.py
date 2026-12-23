"""Numerical loss/gradient contracts for the shared hard/soft BCE path."""
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from emoprm.critic import patch_forward, shuffled_indices


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(5, 11, bias=False).double()
        self.loss_function = lambda **kwargs: None
        self.config = SimpleNamespace()

    def forward(self, input_ids=None, labels=None, **kwargs):
        logits = self.lm_head(input_ids)
        loss = self.loss_function(logits=logits, labels=labels) if labels is not None else None
        return SimpleNamespace(logits=logits, loss=loss)


class GroupedBCETest(unittest.TestCase):
    def test_matches_direct_binary_logit_loss_and_gradients(self):
        torch.manual_seed(11)
        dense, sparse = Toy(), Toy()
        sparse.load_state_dict(dense.state_dict())
        x = torch.randn(1, 13, 5, dtype=torch.float64, requires_grad=True)
        z = x.detach().clone().requires_grad_()
        labels = torch.full((1, 13), -100, dtype=torch.long)
        labels[0, 10] = 4  # Rating at position 10 uses logits at position 9.
        logits = dense.lm_head(x)
        expected = F.binary_cross_entropy_with_logits(logits[0, 9, 4] - logits[0, 9, 2],
                                                      torch.tensor(.25, dtype=torch.float64)) * 1.7
        patch_forward(Toy)
        actual = sparse(input_ids=z, labels=labels, soft_target=.25, sample_weight=1.7,
                        positive_token_id=4, negative_token_id=2)
        self.assertEqual(actual.logits.shape, (1, 1, 11))
        self.assertAlmostEqual(actual.loss.item(), expected.item(), places=8)
        expected.backward()
        actual.loss.backward()
        torch.testing.assert_close(x.grad, z.grad, atol=1e-8, rtol=1e-7)
        torch.testing.assert_close(dense.lm_head.weight.grad, sparse.lm_head.weight.grad, atol=1e-8, rtol=1e-7)
        self.assertEqual(sparse(input_ids=z).logits.shape, (1, 13, 11))

    def test_hard_and_soft_share_the_same_operation(self):
        patch_forward(Toy)
        model = Toy()
        x = torch.randn(1, 4, 5, dtype=torch.float64)
        labels = torch.tensor([[-100, -100, 4, 1]])
        hard = model(input_ids=x, labels=labels, soft_target=0.0, sample_weight=1.0,
                     positive_token_id=4, negative_token_id=2).loss
        soft = model(input_ids=x, labels=labels, soft_target=.2, sample_weight=1.0,
                     positive_token_id=4, negative_token_id=2).loss
        logit = model.lm_head(x)[0, 1, 4] - model.lm_head(x)[0, 1, 2]
        self.assertAlmostEqual(hard.item(), F.binary_cross_entropy_with_logits(logit, torch.tensor(0.).double()).item(), places=6)
        self.assertAlmostEqual(soft.item(), F.binary_cross_entropy_with_logits(logit, torch.tensor(.2).double()).item(), places=6)

    def test_batch_and_rating_position_guards(self):
        patch_forward(Toy)
        model = Toy()
        with self.assertRaisesRegex(ValueError, 'batch size 1'):
            model(input_ids=torch.randn(2, 3, 5).double(), labels=torch.zeros(2, 3, dtype=torch.long),
                  soft_target=1., sample_weight=1., positive_token_id=4, negative_token_id=2)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            model(input_ids=torch.randn(1, 3, 5).double(), labels=torch.full((1, 3), -100),
                  soft_target=1., sample_weight=1., positive_token_id=4, negative_token_id=2)

    def test_order_is_seeded_and_covers_exact_update_budget(self):
        a = shuffled_indices([0, 1, 2], updates=5, accumulation=4, seed=7)
        self.assertEqual(a, shuffled_indices([0, 1, 2], 5, 4, 7))
        self.assertEqual(len(a), 20)
        self.assertEqual(set(a), {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
