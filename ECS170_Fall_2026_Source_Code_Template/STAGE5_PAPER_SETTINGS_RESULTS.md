# Stage 5 results with the GCN paper's settings

Kipf and Welling, "Semi-Supervised Classification with Graph Convolutional Networks" (arXiv 1609.02907). Settings from Section 5.2 and 6.1: no bias terms, Glorot weights, row-normalized features, 16 hidden units, dropout 0.5, Adam with learning rate 0.01, L2 5e-4 on the first layer only, at most 200 epochs, early stopping after 10 epochs without a lower validation loss. Nothing was tuned. These runs were added after the tuned single-split runs (`STAGE5_CORA_RESULTS.md`, `STAGE5_CITESEER_PUBMED_RESULTS.md`), which stay on record; the seed 2 test set had already been scored there.

## Test accuracy over 10 random splits

| Dataset | Ours (mean ± standard error) | Paper, random splits | Difference |
|---|---:|---:|---:|
| Cora | 81.50 ± 0.51 | 80.1 ± 0.5 | +1.40 |
| CiteSeer | 64.58 ± 0.56 | 67.9 ± 0.5 | -3.32 |
| PubMed | 78.62 ± 1.01 | 78.9 ± 0.7 | -0.28 |

## How our evaluation differs from the paper's

- Splits keep this project's sizes (split seeds 2 to 11, model seed equal to split seed; seed 2 is the shared saved split). Training has 20 nodes per class as in the paper. Validation has 70 / 60 / 30 nodes (Cora / CiteSeer / PubMed) instead of 500.
- Test sets are class-balanced (150 / 200 / 200 per class). The paper tests on 1,000 nodes.
- The supplied CiteSeer graph has 3,312 nodes and 4,715 links; the paper lists 3,327 and 4,732. Its 124 self-links get extra weight in the supplied loader's preprocessing.

## Effect of class balance (estimate)

Weighting each class's recall from the same predictions by that class's share of the whole graph, instead of equally:

| Dataset | Balanced test (as scored) | Reweighted to class shares | Paper |
|---|---:|---:|---:|
| Cora | 81.50 ± 0.51 | 79.93 ± 0.65 | 80.1 |
| CiteSeer | 64.58 ± 0.56 | 68.00 ± 0.55 | 67.9 |
| PubMed | 78.62 ± 1.01 | 77.29 ± 1.02 | 78.9 |

This suggests the CiteSeer gap mainly comes from balanced testing: its AI class is 7.5% of the graph but one sixth of our test set. It is a reweighting of our predictions, not a run on the paper's splits.

## Reproduce

From the template root. The output folder must not already exist. Runs used `OMP_NUM_THREADS=4` on CPU.

```sh
python script/stage_5_script/run_paper_settings.py --output result/stage_5_result/paper_settings
```

Each split saves `run.json` (settings, node IDs, history, test metrics and predictions), `model.pt` and `learning_curves.png`; `summary.json` holds the table above.
