"""Runner checks on a small synthetic graph with two clusters."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from local_code.stage_5_code.Method_GCN import Method_GCN
from script.stage_5_script.run_experiments import evaluate, run_experiment


def two_cluster_graph():
    """20 nodes in two disconnected chains; features carry a noisy hint of the class."""
    torch.manual_seed(0)
    labels = torch.arange(2).repeat_interleave(10)
    features = torch.rand(20, 4) * 0.2
    features[torch.arange(20), labels] += 1
    dense = torch.eye(20)
    for start in (0, 10):
        for i in range(start, start + 9):
            dense[i, i + 1] = dense[i + 1, i] = 1
    scale = torch.diag(dense.sum(1) ** -0.5)
    return {
        'graph': {'X': features, 'y': labels,
                  'utility': {'A': (scale @ dense @ scale).to_sparse(),
                              'class_names': ['a', 'b'],
                              'reverse_idx': {row: 100 + row for row in range(20)}}},
        'train_test_val': {'idx_train': torch.tensor([0, 1, 10, 11]),
                           'idx_val': torch.tensor([2, 3, 12, 13]),
                           'idx_test': torch.tensor([17, 4, 18, 5])},
    }


SETTINGS = {'dataset': 'synthetic', 'seed': 2, 'epochs': 40, 'hidden_dim': 8, 'dropout': 0.5,
            'learning_rate': 0.01, 'weight_decay': 5e-4, 'normalize_features': False,
            'evaluate_test': True}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_in(self, name, loaded=None, **changes):
        run_experiment(loaded or two_cluster_graph(), {**SETTINGS, **changes}, self.root / name)
        return json.loads((self.root / name / 'run.json').read_text())

    def test_learns_and_saves_consistent_results(self):
        record = self.run_in('run')
        history, test = record['history'], record['metrics']['test']
        self.assertTrue(all(len(values) == 40 for values in history.values()))
        self.assertLess(history['train_loss'][-1], history['train_loss'][0])
        self.assertEqual((test['correct'], test['total'], test['accuracy']), (4, 4, 1.0))
        # predictions keep the saved test order and original node IDs
        predictions = record['test_predictions']
        self.assertEqual(predictions['node_ids'], [117, 104, 118, 105])
        self.assertEqual(predictions['true'], [1, 0, 1, 0])
        self.assertTrue((self.root / 'run' / 'learning_curves.png').is_file())
        self.assertRaises(FileExistsError, self.run_in, 'run')

    def test_saved_weights_reproduce_the_reported_score(self):
        record, loaded = self.run_in('run'), two_cluster_graph()
        graph = loaded['graph']
        model = Method_GCN(4, 2, hidden_dim=8)
        model.load_state_dict(torch.load(self.root / 'run' / 'model.pt', weights_only=True))
        loss, _, _ = evaluate(model, graph['X'], graph['utility']['A'], graph['y'],
                              loaded['train_test_val']['idx_test'])
        self.assertAlmostEqual(loss, record['metrics']['test']['loss'], places=6)

    def test_test_labels_never_affect_training(self):
        changed = two_cluster_graph()
        test_rows = changed['train_test_val']['idx_test']
        changed['graph']['y'][test_rows] = 1 - changed['graph']['y'][test_rows]
        first, second = self.run_in('first'), self.run_in('second', changed)
        self.assertEqual(first['history'], second['history'])

    def test_validation_only_run_has_no_test_results(self):
        record = self.run_in('run', evaluate_test=False)
        self.assertNotIn('test', record['metrics'])
        self.assertIsNone(record['test_predictions'])

    def test_same_seed_repeats(self):
        self.assertEqual(self.run_in('first')['history'], self.run_in('second')['history'])


if __name__ == '__main__':
    unittest.main()
