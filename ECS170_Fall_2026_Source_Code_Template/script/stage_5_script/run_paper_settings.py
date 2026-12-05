"""Train the GCN with the settings of Kipf & Welling (arXiv 1609.02907) on random splits.

No biases, Glorot weights, row-normalized features, dropout 0.5, 16 hidden units, Adam 0.01,
L2 5e-4 on the first layer only, at most 200 epochs, stop after 10 epochs without a lower
validation loss. Nothing is tuned here. Splits use this project's sizes (seeds 2 to 11;
seed 2 is the saved shared split), not the paper's 500 validation / 1,000 test nodes.

    python script/stage_5_script/run_paper_settings.py --output result/stage_5_result/paper_settings
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from local_code.stage_2_code.Convergence_Plots import save_convergence_plots
from local_code.stage_2_code.Evaluate_Metrics import compute_metrics
from local_code.stage_5_code.Dataset_Loader_Node_Classification import DATA_ROOT, DATASETS, Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from script.stage_5_script.inspect_data import make_split
from script.stage_5_script.run_experiments import evaluate

SETTINGS = {'hidden_dim': 16, 'dropout': 0.5, 'learning_rate': 0.01, 'weight_decay_first_layer': 5e-4,
            'max_epochs': 200, 'patience': 10, 'bias': False, 'init': 'glorot_uniform',
            'normalize_features': True}
PAPER_RANDOM_SPLITS = {'cora': (80.1, 0.5), 'citeseer': (67.9, 0.5), 'pubmed': (78.9, 0.7)}


def build_model(feature_count, class_count, seed):
    model = Method_GCN(feature_count, class_count, hidden_dim=SETTINGS['hidden_dim'],
                       dropout=SETTINGS['dropout'], seed=seed)
    for layer in (model.layer1, model.layer2):
        layer.bias = None
        nn.init.xavier_uniform_(layer.weight)
    return model


def train(model, features, adjacency, labels, train_rows, val_rows):
    optimizer = torch.optim.Adam(
        [{'params': [model.layer1.weight], 'weight_decay': SETTINGS['weight_decay_first_layer']},
         {'params': [model.layer2.weight]}], lr=SETTINGS['learning_rate'])
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best, waited = float('inf'), 0
    for _ in range(SETTINGS['max_epochs']):
        model.train()
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(features, adjacency)[train_rows], labels[train_rows]).backward()
        optimizer.step()
        for split, rows in (('train', train_rows), ('val', val_rows)):
            loss, accuracy, _ = evaluate(model, features, adjacency, labels, rows)
            history[f'{split}_loss'].append(loss)
            history[f'{split}_acc'].append(accuracy)
        if history['val_loss'][-1] < best:
            best, waited = history['val_loss'][-1], 0
        else:
            waited += 1
            if waited == SETTINGS['patience']:
                break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(2, 12)))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')

    summary = {}
    for name in DATASETS:
        graph = Dataset_Loader(name).load()['graph']
        features = graph['X'] / graph['X'].sum(1, keepdim=True).clamp(min=1e-12)
        labels, adjacency = graph['y'], graph['utility']['A']
        class_names = graph['utility']['class_names']
        accuracies, epochs = [], []
        for seed in args.seeds:
            split = make_split(DATA_ROOT, name, seed)
            rows = {key: torch.tensor([graph['node'][i] for i in split[key]]) for key in ('train', 'val', 'test')}
            model = build_model(features.shape[1], len(class_names), seed)
            history = train(model, features, adjacency, labels, rows['train'], rows['val'])
            loss, _, predicted = evaluate(model, features, adjacency, labels, rows['test'])
            true, predicted = labels[rows['test']].numpy(), predicted.numpy()
            test = {'loss': loss, 'correct': int((true == predicted).sum()), 'total': len(true),
                    **compute_metrics(true, predicted, labels=list(range(len(class_names))))}

            folder = args.output / name / f'split{seed}'
            folder.mkdir(parents=True)
            record = {'settings': {**SETTINGS, 'dataset': name, 'seed': seed},
                      'split': split, 'epochs_run': len(history['val_loss']), 'history': history,
                      'metrics': {'test': test},
                      'test_predictions': {'node_ids': split['test'], 'true': true.tolist(),
                                           'predicted': predicted.tolist()}}
            (folder / 'run.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
            torch.save(model.state_dict(), folder / 'model.pt')
            save_convergence_plots(history, folder / 'learning_curves.png',
                                   title=f'{name} GCN, paper settings, seed {seed}')
            accuracies.append(100 * test['accuracy'])
            epochs.append(record['epochs_run'])

        paper_mean, paper_error = PAPER_RANDOM_SPLITS[name]
        summary[name] = {
            'seeds': args.seeds, 'test_accuracy': accuracies, 'epochs_run': epochs,
            'mean': statistics.mean(accuracies),
            'standard_error': statistics.stdev(accuracies) / len(accuracies) ** 0.5 if len(accuracies) > 1 else 0.0,
            'paper_random_splits_mean': paper_mean, 'paper_random_splits_standard_error': paper_error}
        s = summary[name]
        print(f"{name}: {s['mean']:.2f} +- {s['standard_error']:.2f} (paper {paper_mean} +- {paper_error}) "
              f"per split {[round(a, 1) for a in accuracies]} epochs {epochs}", flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
