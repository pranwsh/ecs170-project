# Stage 5 CiteSeer and PubMed results

Same model, runner, five settings, seeds, and selection rule as `STAGE5_CORA_RESULTS.md`. Every run is 200 epochs with Adam and weight decay 5e-4, and the final-epoch model is the one scored. Each test set was scored once, after the setting was selected.

## Validation comparison

Mean final-epoch validation results over seeds 2 to 6. Baseline: hidden 16, dropout 0.5, learning rate 0.01, features as supplied. Each other row changes one setting. Selection rule, set before the runs: highest mean validation accuracy, ties by lower mean validation loss.

### CiteSeer (60 validation nodes, one node is 1.7 points)

| Setting | Validation accuracy (mean ± std) | Validation loss | Training accuracy |
|---|---:|---:|---:|
| Row-normalized features (selected) | 58.00% ± 2.17 | 1.116 | 99.2% |
| Baseline | 57.00% ± 1.39 | 1.373 | 100.0% |
| Learning rate 0.005 | 56.67% ± 2.36 | 1.238 | 100.0% |
| Dropout 0.8 | 56.00% ± 2.53 | 1.296 | 100.0% |
| Hidden 64 | 55.00% ± 4.56 | 1.456 | 100.0% |

### PubMed (30 validation nodes, one node is 3.3 points)

| Setting | Validation accuracy (mean ± std) | Validation loss | Training accuracy |
|---|---:|---:|---:|
| Dropout 0.8 (selected) | 79.33% ± 2.79 | 0.492 | 100.0% |
| Row-normalized features | 78.67% ± 2.98 | 0.505 | 100.0% |
| Baseline | 77.33% ± 1.49 | 0.513 | 100.0% |
| Hidden 64 | 77.33% ± 1.49 | 0.564 | 100.0% |
| Learning rate 0.005 | 76.67% ± 0.00 | 0.501 | 100.0% |

The gaps between the top settings are about one validation node or less, so this does not show that any setting is better. The row-normalized runs on both datasets reached their lowest validation loss between epochs 191 and 200 and may not have finished improving.

## Final test results (seed 2)

| Dataset | Setting | Correct / test | Accuracy | Macro P | Macro R | Macro F1 | Test loss | Train acc | Val acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CiteSeer | Row-normalized features | 789 / 1,200 | 65.75% | 0.662 | 0.658 | 0.653 | 1.110 | 99.2% | 60.0% |
| PubMed | Dropout 0.8 | 492 / 600 | 82.00% | 0.826 | 0.820 | 0.819 | 0.511 | 100.0% | 76.7% |

Neither reaches the team's 95% target or 90% fallback: CiteSeer is 24.25 points below the fallback and PubMed 8 points below. Test variation across seeds was not measured.

CiteSeer per class (200 test nodes each):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| AI | 0.516 | 0.405 | 0.454 |
| Agents | 0.780 | 0.800 | 0.790 |
| DB | 0.819 | 0.635 | 0.715 |
| HCI | 0.703 | 0.780 | 0.739 |
| IR | 0.567 | 0.805 | 0.665 |
| ML | 0.588 | 0.520 | 0.552 |

PubMed per class (200 test nodes each, class names as supplied):

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0 | 0.862 | 0.840 | 0.851 |
| 1 | 0.761 | 0.905 | 0.826 |
| 2 | 0.856 | 0.715 | 0.779 |

## Learning curves

`result/stage_5_result/citeseer_final/learning_curves.png` and `result/stage_5_result/pubmed_final/learning_curves.png`.

- CiteSeer: training loss falls from 1.801 to 0.288. Validation loss ends near its minimum (1.099 at epoch 198, 1.100 final). Validation accuracy peaks at 68.3% (first at epoch 62) and ends at 60.0%.
- PubMed: training loss falls from 1.098 to 0.142. Validation loss reaches 0.505 at epoch 190 and ends at 0.509. Validation accuracy is 76.7% at the end, which is also its maximum (first at epoch 83).

## Reproduce

From the template root. Output folders must not already exist. Runs used `OMP_NUM_THREADS=4` on CPU.

```sh
for d in citeseer pubmed; do
  for s in 2 3 4 5 6; do
    run="python script/stage_5_script/run_experiments.py --dataset $d --seed $s"
    out=result/stage_5_result/${d}_validation
    $run --output $out/baseline_seed$s
    $run --hidden-dim 64 --output $out/hidden64_seed$s
    $run --dropout 0.8 --output $out/dropout08_seed$s
    $run --learning-rate 0.005 --output $out/lr0005_seed$s
    $run --normalize-features --output $out/rownorm_seed$s
  done
done
python script/stage_5_script/run_experiments.py --dataset citeseer --normalize-features --evaluate-test --output result/stage_5_result/citeseer_final
python script/stage_5_script/run_experiments.py --dataset pubmed --dropout 0.8 --evaluate-test --output result/stage_5_result/pubmed_final
```
