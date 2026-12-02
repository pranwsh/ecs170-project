# ECS 170 Stage 5 - Four-Person Work Distribution

## Goal

Implement a graph convolutional network (GCN) in the course template. Use node features and citation links to learn node embeddings and predict paper categories. Train and evaluate separately on Cora, CiteSeer, and PubMed. Generate learning curves for all three and submit a report of at most five pages using the course template.

The team aims for about **95% test accuracy per dataset**, with **above 90%** as the fallback goal. These are team targets. Report each dataset's measured result and whether it reached either target.

## Supplied data and required splits

Paths are relative to `ECS170_Fall_2026_Source_Code_Template/`. Each dataset under `data/stage_5_data/` has a `node` file containing IDs, features, and labels and a `link` file containing directed citation links.

| Dataset | Nodes | Link rows | Features | Classes | Training nodes | Test nodes |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 2,708 | 5,429 | 1,433 | 7 | 140 (20 per class) | 1,050 (150 per class) |
| CiteSeer | 3,312 | 4,715 | 3,703 | 6 | 120 (20 per class) | 1,200 (200 per class) |
| PubMed | 19,717 | 44,324 | 500 | 3 | 60 (20 per class) | 600 (200 per class) |

The dataset README specifies random sampling by class. The supplied loader's index ranges are examples. Persist the sampled node IDs and seed so everyone can reproduce the same disjoint training and test sets.

### Download and extract the shared data

After pulling `main`, run `git lfs pull --include="ECS170_Fall_2026_Source_Code_Template/data/stage_5_data/*/node"` from the repository root to fetch the three large node files.

The original [stage_5_data.zip](https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view) and [instructor's loader](https://drive.google.com/file/d/1Lfgnj6JtIab2dbbkw9E-EoXmcRp1kU5o/view) are also available. Extract the ZIP's `stage_5_data/` folder into the template's `data/` directory and place the loader alongside `ReadMe.pdf`.

## Workload summary

| Member | Shared component | Experiment or report ownership |
|---|---|---|
| Daniel Park | Dataset loader, graph preparation, and reproducible splits | Dataset verification and preprocessing section |
| Person 2 - Amar Thota | Shared GCN model and embedding output | Cora experiments and architecture section |
| Person 3 - Anant Madhok | Reuse evaluation and learning-curve helpers | CiteSeer experiments, evaluation section, and report assembly |
| Person 4 - Pranesh Kumar | Training, runner, and result saving | PubMed experiments and results section |

## Daniel - Data and splits

1. Inspect the three datasets and record feature widths, label counts, and link counts. Verify unique node IDs and that link endpoints resolve to node rows.
2. Adapt the instructor's loader in `local_code/stage_5_code/` so it imports the repo's `local_code.base_class.dataset`. Map node IDs to row indices and class labels to deterministic integer IDs. Preserve the original node IDs and class names for interpretation.
3. Follow the supplied loader's graph preprocessing. Symmetrize citation links, add the identity matrix, and normalize the sparse adjacency. CiteSeer has 124 existing self-links. Adding the identity increases those diagonal entries by one before normalization. Verify the shape, symmetry, and finite values.
4. Publish one seeded split file per dataset containing the original node IDs. Verify sizes, per-class counts, and disjointness against the table. Have the loader map the saved IDs to row indices. If tuning is planned, also save a validation partition drawn from nodes outside the required train and test sets.
5. Hand off the verified loader and split files. Supply the dataset and preprocessing report section. If CiteSeer or PubMed hits memory pressure during a smoke test, parse features directly as float32.

## Person 2 - GCN and Cora

1. Implement one reusable two-layer GCN in `local_code/stage_5_code/`. Use sparse adjacency multiplication, expose the hidden node embeddings, and return raw class scores for cross-entropy. Make input width and class count configurable for all three datasets.
2. Verify the forward pass, embedding and output shapes, and gradient flow on a small synthetic graph.
3. Run the Cora smoke test and experiment through the shared runner. Deliver its learning curves, test metrics, and Cora results. Write the architecture and embedding section.

## Person 3 - Evaluation, CiteSeer, and report assembly

1. Reuse Stage 2's `compute_metrics` and `save_convergence_plots` where they fit. Report test accuracy and the correct and total counts. Include macro F1, per-class results, or error analysis if they help interpret the results.
2. Run the CiteSeer smoke test and experiment through the shared runner. Verify that plots reflect the saved history and label the dataset and partition. Write the evaluation method and CiteSeer results.
3. Assemble everyone's finished text, figures, and tables into the supplied template and verify the five-page limit.

## Person 4 - Training, PubMed, and result saving

1. Implement full-graph training and a runner in `script/stage_5_script/` that selects the dataset, model seed, and training settings and loads Daniel's saved split. Initialize fresh weights for each independent run. Use cross-entropy on training nodes only, keep the adjacency sparse, and support CPU execution. GPU support is optional.
2. Record per-epoch `train_loss` and `train_acc`. Add `val_loss` and `val_acc` when using validation. Evaluate in evaluation mode with gradients disabled. Save the settings, split reference, history, and metrics in one JSON file per run under `result/stage_5_result/` alongside the learning-curve figure. Save weights or per-node predictions if needed.
3. Verify the runner on PubMed and coordinate the Cora and CiteSeer smoke tests with their owners. Run PubMed and supply its curves, test metrics, and results discussion.

## Shared interfaces

| Component | Contract |
|---|---|
| Data loader | Preserve the supplied `graph` structure with features `X` of shape `(N, F)`, integer labels `y` of shape `(N,)`, sparse normalized adjacency `utility['A']` of shape `(N, N)`, and node ID mappings. |
| Partitions | The loader returns tensor row indices from Daniel's saved node IDs for the selected dataset. |
| GCN | Accept `X` and normalized adjacency. Expose hidden embeddings of shape `(N, H)` and return logits of shape `(N, C)`. |
| Training and evaluation | Use the full graph for message passing. Index logits and labels by training rows for the loss and by test rows for final metrics. |
| Results | Plot from saved history and pass `true_y` and `pred_y` to the metrics helper in the same saved test order. |

## Experiment and completion checks

Start with one two-layer baseline per dataset. To pursue the accuracy goal, use the saved validation partition for a small set of comparisons, such as hidden width, dropout, or learning rate. Skip validation for a baseline with fixed settings. Choose the configuration and training duration using validation results when tuning, then evaluate the selected model on the test set once. Keep the instructor's training and test counts fixed. If a dataset falls short, report the measured score and the gap to the target.

1. Verify the loader and persisted splits for all three graphs.
2. Verify that the same GCN and runner produce node embeddings, learning curves, and final test results on all three datasets.
3. Record the settings and seeds for every reported run. Include each dataset's curves and test results in the report.
4. Submit the assembled report using the course template within the five-page limit.

## Sources

- `ECS_170_Fall_2026_Project_Description.docx.pdf`, page 5, requirements 5-1 through 5-6.
- [Stage 5 dataset README](ECS170_Fall_2026_Source_Code_Template/data/stage_5_data/ReadMe.pdf) and the supplied graph files and loader.
- [Course report template](https://docs.google.com/document/d/1fLUhtUe_Rm4x-sL4N-LxBJ57k0enaCEnQNvWwTUkNY0/edit).
