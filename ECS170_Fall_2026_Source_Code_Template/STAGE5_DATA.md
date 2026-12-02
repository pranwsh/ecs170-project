# Stage 5 data handoff

Run these commands from the repository root to get and verify the Stage 5 data.

```powershell
git lfs pull --include="ECS170_Fall_2026_Source_Code_Template/data/stage_5_data/*/node"
python ECS170_Fall_2026_Source_Code_Template/script/stage_5_script/inspect_data.py
```

The verification script uses NumPy, SciPy, and PyTorch. It checks the saved splits against their seed, loads each graph, checks that adjacency is finite and symmetric, and prints the dataset sizes, class counts, and split sizes.

## Runner integration

Use the template directory on the Python import path, as for the earlier stages.

```python
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

loaded = Dataset_Loader("cora").load()  # Also "citeseer" or "pubmed"
graph = loaded["graph"]
features, labels, adjacency = graph["X"], graph["y"], graph["utility"]["A"]
partitions = loaded["train_test_val"]
train_rows = partitions["idx_train"]
validation_rows = partitions["idx_val"]
test_rows = partitions["idx_test"]
```

The loader returns dense float32 features, int64 labels and partition indices, and coalesced float32 sparse COO adjacency. `graph["node"]` maps original node IDs to row indices. `graph["utility"]["reverse_idx"]` maps back to original IDs, and `graph["utility"]["class_names"]` lists labels in integer class order. `graph["edge"]` holds the raw link rows with endpoints mapped to tensor row indices. Each load uses the saved split for that dataset and preserves its row order.

The committed splits under `data/stage_5_data/splits/` use seed 2. To reproduce them, run the inspection command with `--write-splits --seed 2`. Use the saved validation indices for tuning, then score the selected configuration on the reserved test indices.

## Report contribution

We used three citation networks. Each node represents a paper and has an instructor-supplied feature vector and category label. Each link identifies a citation between two papers. We mapped paper IDs to tensor rows and categorical labels to consecutive integers in sorted class order. Following the supplied loader, we made citation adjacency symmetric using the larger directional edge weight, added the identity matrix, and normalized the result as `D^(-1/2) (A + I) D^(-1/2)`, where `D` contains row sums after adding the identity. This increases the diagonal weight of the 124 existing CiteSeer self-links before normalization. We kept the adjacency sparse for full-graph message passing.

| Dataset | Nodes | Citation rows | Features | Classes | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 5,429 | 1,433 | 7 | 140 | 70 | 1,050 |
| CiteSeer | 3,312 | 4,715 | 3,703 | 6 | 120 | 60 | 1,200 |
| PubMed | 19,717 | 44,324 | 500 | 3 | 60 | 30 | 600 |

We sampled nodes independently within each class without replacement using seed 2. Each class contributed 20 training nodes and 10 validation nodes. Cora contributed 150 test nodes per class, and CiteSeer and PubMed each contributed 200. All three partitions were disjoint. We stored original node IDs so each experiment uses the same partitions. The full graph supplies features and connectivity, training labels determine the loss, and the reserved test labels are used for final scoring.
