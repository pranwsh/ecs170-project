"""Train the Stage 5 GCN on one citation graph and save the run.

Validation numbers are always recorded. Test nodes are only scored with --evaluate-test,
so use that once, after the settings have been picked on validation.

    python script/stage_5_script/run_experiments.py --dataset cora --output result/stage_5_result/cora_baseline
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from local_code.stage_2_code.Convergence_Plots import save_convergence_plots
from local_code.stage_2_code.Evaluate_Metrics import compute_metrics, per_class_metrics
from local_code.stage_5_code.Dataset_Loader_Node_Classification import DATASETS, Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN


def evaluate(model, features, adjacency, labels, rows):
    """Return (loss, accuracy, predictions) for the given rows, with dropout off."""
    model.eval()
    with torch.no_grad():
        scores = model(features, adjacency)[rows]
    predictions = scores.argmax(1)
    loss = nn.functional.cross_entropy(scores, labels[rows]).item()
    return loss, (predictions == labels[rows]).float().mean().item(), predictions


def train(model, features, adjacency, labels, train_rows, val_rows,
          *, epochs, learning_rate, weight_decay):
    """Full-graph training; only the training rows enter the loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        scores = model(features, adjacency)[train_rows]
        nn.functional.cross_entropy(scores, labels[train_rows]).backward()
        optimizer.step()
        for split, rows in (('train', train_rows), ('val', val_rows)):
            loss, accuracy, _ = evaluate(model, features, adjacency, labels, rows)
            history[f'{split}_loss'].append(loss)
            history[f'{split}_acc'].append(accuracy)
    return history


def run_experiment(loaded, settings, output):
    """Train a fresh model, then write run.json, model.pt and learning_curves.png."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    graph, parts = loaded['graph'], loaded['train_test_val']
    features, labels, adjacency = graph['X'], graph['y'], graph['utility']['A']
    if settings['normalize_features']:
        features = features / features.sum(1, keepdim=True).clamp(min=1e-12)
    class_names = graph['utility']['class_names']
    if not len(parts['idx_val']):
        raise ValueError('the split has no validation nodes')

    # the model seeds torch, so initial weights and dropout masks both follow the seed
    model = Method_GCN(features.shape[1], len(class_names), hidden_dim=settings['hidden_dim'],
                       dropout=settings['dropout'], seed=settings['seed'])
    history = train(model, features, adjacency, labels, parts['idx_train'], parts['idx_val'],
                    epochs=settings['epochs'], learning_rate=settings['learning_rate'],
                    weight_decay=settings['weight_decay'])

    metrics = {}
    for split in ('train', 'val'):
        metrics[split] = {'loss': history[f'{split}_loss'][-1], 'accuracy': history[f'{split}_acc'][-1]}
    predictions = None
    if settings['evaluate_test']:
        rows = parts['idx_test']
        loss, _, predicted = evaluate(model, features, adjacency, labels, rows)
        true, predicted = labels[rows].numpy(), predicted.numpy()
        class_ids = list(range(len(class_names)))
        metrics['test'] = {'loss': loss, 'correct': int((true == predicted).sum()), 'total': len(true),
                           **compute_metrics(true, predicted, labels=class_ids),
                           'per_class': per_class_metrics(true, predicted, labels=class_ids)}
        predictions = {'node_ids': [graph['utility']['reverse_idx'][row] for row in rows.tolist()],
                       'true': true.tolist(), 'predicted': predicted.tolist()}

    record = {'settings': {**settings, 'parameter_count': model.count_params(),
                           'torch_version': torch.__version__},
              'class_names': class_names,
              'partition_sizes': {key: len(rows) for key, rows in parts.items()},
              'history': history, 'metrics': metrics, 'test_predictions': predictions}
    output.mkdir(parents=True)
    (output / 'run.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    torch.save(model.state_dict(), output / 'model.pt')
    scored = 'test scored' if settings['evaluate_test'] else 'validation only'
    save_convergence_plots(history, output / 'learning_curves.png',
                           title=f"{settings['dataset']} GCN, seed {settings['seed']} ({scored})")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden-dim', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--normalize-features', action='store_true',
                        help='scale each node feature row to sum to 1')
    parser.add_argument('--evaluate-test', action='store_true', help='final runs only')
    args = vars(parser.parse_args(argv))
    output = args.pop('output')
    if args['epochs'] < 1:
        parser.error('--epochs must be positive')
    loader = Dataset_Loader(args['dataset'])
    args['split_file'] = loader.split_path.relative_to(ROOT).as_posix()
    args['split_sha256'] = hashlib.sha256(loader.split_path.read_bytes()).hexdigest()
    metrics = run_experiment(loader.load(), args, output)
    for split, values in metrics.items():
        print(f"{split}: loss {values['loss']:.4f} accuracy {values['accuracy']:.4f}")


if __name__ == '__main__':
    main()
