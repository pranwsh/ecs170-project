# Stage 5 Cora results

Model: two-layer GCN (`local_code/stage_5_code/Method_GCN.py`), `H = ReLU(A (X W1 + b1))`, logits `A (H W2 + b2)`, with dropout before each layer. Training is full-graph with Adam and cross-entropy on the 140 training nodes. Weight decay applies to all parameters. The final-epoch model is the one scored.

## Validation comparison

Mean of the final-epoch validation results over seeds 2 to 6, on 70 validation nodes (one node is 1.4 points). Baseline: hidden 16, dropout 0.5, learning rate 0.01, weight decay 5e-4, 200 epochs, features as supplied. Each other row changes one setting.

| Setting | Validation accuracy (mean ± std) | Validation loss | Training accuracy |
|---|---:|---:|---:|
| Dropout 0.8 | 84.86% ± 1.63 | 0.468 | 98.7% |
| Row-normalized features | 84.86% ± 1.28 | 0.698 | 98.0% |
| Learning rate 0.005 | 83.71% ± 1.28 | 0.484 | 99.7% |
| Hidden 64 | 83.43% ± 2.17 | 0.538 | 100.0% |
| Baseline | 83.43% ± 1.28 | 0.532 | 99.7% |

Selection rule, set before the runs: highest mean validation accuracy, ties by lower mean validation loss. Dropout 0.8 and row normalization tied at 297 of 350 correct, so dropout 0.8 was selected on loss. The gaps between settings are about one validation node, so this does not show that any setting is better. The row-normalized runs reached their lowest validation loss near epoch 198 and may not have finished improving.

## Final test result

One run of the selected setting with seed 2: **845 / 1,050 correct, 80.48% accuracy**, macro precision 0.805, macro recall 0.805, macro F1 0.804, test loss 0.611. Training accuracy was 98.6% and validation accuracy 82.9%. This is below the team's 90% fallback target by 9.5 points. Test variation across seeds was not measured.

| Class (150 test nodes each) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Case_Based | 0.846 | 0.767 | 0.804 |
| Genetic_Algorithms | 0.892 | 0.933 | 0.912 |
| Neural_Networks | 0.779 | 0.727 | 0.752 |
| Probabilistic_Methods | 0.816 | 0.827 | 0.821 |
| Reinforcement_Learning | 0.840 | 0.873 | 0.856 |
| Rule_Learning | 0.799 | 0.820 | 0.809 |
| Theory | 0.665 | 0.687 | 0.675 |

Learning curves: `result/stage_5_result/cora_final/learning_curves.png`. Training loss keeps falling while validation loss is lowest near epoch 100 and rises slightly after, with a large train/validation gap.

## Reproduce

From the template root. Output folders must not already exist. Runs used `OMP_NUM_THREADS=4` on CPU.

```sh
for s in 2 3 4 5 6; do
  run="python script/stage_5_script/run_experiments.py --dataset cora --seed $s"
  out=result/stage_5_result/cora_validation
  $run --output $out/baseline_seed$s
  $run --hidden-dim 64 --output $out/hidden64_seed$s
  $run --dropout 0.8 --output $out/dropout08_seed$s
  $run --learning-rate 0.005 --output $out/lr0005_seed$s
  $run --normalize-features --output $out/rownorm_seed$s
done
python script/stage_5_script/run_experiments.py --dataset cora --dropout 0.8 --evaluate-test --output result/stage_5_result/cora_final
```

For CiteSeer and PubMed, change `--dataset`, tune without `--evaluate-test`, then score the selected setting once.
