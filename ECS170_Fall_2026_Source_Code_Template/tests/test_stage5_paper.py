import unittest

from script.stage_5_script.run_paper_settings import build_model, train
from tests.test_stage5_runner import two_cluster_graph


class PaperSettingsTests(unittest.TestCase):
    def test_no_biases_and_early_stop_when_validation_loss_rises(self):
        graph, parts = two_cluster_graph()['graph'], two_cluster_graph()['train_test_val']
        labels = graph['y'].clone()
        labels[parts['idx_val']] = 1 - labels[parts['idx_val']]  # fitting train now hurts validation
        model = build_model(4, 2, seed=2)
        self.assertEqual([name for name, _ in model.named_parameters()], ['layer1.weight', 'layer2.weight'])
        history = train(model, graph['X'], graph['utility']['A'], labels, parts['idx_train'], parts['idx_val'])
        losses = history['val_loss']
        self.assertLess(len(losses), 200)
        self.assertEqual(len(losses) - 1 - losses.index(min(losses)), 10)


if __name__ == '__main__':
    unittest.main()
