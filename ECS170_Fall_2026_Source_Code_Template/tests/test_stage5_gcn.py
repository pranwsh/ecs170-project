"""GCN checks on a small synthetic graph."""

import unittest

import torch
from torch import nn

from local_code.stage_5_code.Method_GCN import Method_GCN


def path_graph(n):
    """Normalized sparse adjacency of a path graph with self-loops."""
    dense = torch.eye(n)
    for i in range(n - 1):
        dense[i, i + 1] = dense[i + 1, i] = 1
    scale = torch.diag(dense.sum(1) ** -0.5)
    return (scale @ dense @ scale).to_sparse()


class GCNTests(unittest.TestCase):
    def setUp(self):
        self.adjacency = path_graph(6)
        torch.manual_seed(0)
        self.features = torch.rand(6, 5)

    def test_shapes_and_gradients(self):
        model = Method_GCN(5, 3, hidden_dim=4)
        self.assertEqual(model.embed(self.features, self.adjacency).shape, (6, 4))
        scores = model(self.features, self.adjacency)
        self.assertEqual(scores.shape, (6, 3))
        nn.functional.cross_entropy(scores[:3], torch.tensor([0, 1, 2])).backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertEqual(model.count_params(), 5 * 4 + 4 + 4 * 3 + 3)

    def test_matches_dense_formula(self):
        model = Method_GCN(5, 3, hidden_dim=4).eval()
        dense = self.adjacency.to_dense()
        hidden = torch.relu(dense @ model.layer1(self.features))
        torch.testing.assert_close(model.embed(self.features, self.adjacency), hidden)
        torch.testing.assert_close(model(self.features, self.adjacency), dense @ model.layer2(hidden))

    def test_two_layers_reach_two_hops_only(self):
        model = Method_GCN(5, 3, hidden_dim=16).eval()
        changed = self.features.clone()
        changed[5] += 10
        before = model(self.features, self.adjacency)
        after = model(changed, self.adjacency)
        # node 5 is 3+ hops from nodes 0-2 and within 2 hops of nodes 3-5
        torch.testing.assert_close(before[:3], after[:3])
        self.assertFalse(torch.allclose(before[3:], after[3:]))

    def test_seed_controls_initial_weights(self):
        first, again = Method_GCN(5, 3, seed=4), Method_GCN(5, 3, seed=4)
        other = Method_GCN(5, 3, seed=5)
        torch.testing.assert_close(first.layer1.weight, again.layer1.weight)
        self.assertFalse(torch.equal(first.layer1.weight, other.layer1.weight))


if __name__ == '__main__':
    unittest.main()
