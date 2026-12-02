# p13 Pan-Cancer Benchmark

The `p13` benchmark evaluates PAIRWISE and competing deep learning architectures on 304,632 curated drug-combination records (80/20 train/test split with 5-fold cross-validation on the training set).

## 5-Fold Cross-Validation

| Model | AUROC (mean ± SD) | 95% CI |
|---|---:|---|
| **PAIRWISE** | **0.8520 ± 0.0030** | [0.8494, 0.8547] |
| Multitask-DNN | 0.7812 ± 0.0036 | [0.7780, 0.7843] |
| TranSynergy | 0.7804 ± 0.0031 | [0.7777, 0.7831] |
| DeepDDS | 0.7194 ± 0.0039 | [0.7160, 0.7228] |
| DeepSynergy | 0.7144 ± 0.0037 | [0.7111, 0.7177] |
| MatchMaker | 0.6848 ± 0.0035 | [0.6817, 0.6879] |

## Held-Out Test Set (60,927 Combinations, 17,686 Positive)

| Model | AUROC | 95% CI (1,000 bootstrap) |
|---|---:|---|
| **PAIRWISE** | **0.8444** | [0.8410, 0.8477] |
| TranSynergy | 0.8279 | [0.8245, 0.8316] |
| Multitask-DNN | 0.7849 | [0.7809, 0.7888] |
| DeepSynergy | 0.7243 | [0.7197, 0.7290] |
| DeepDDS | 0.7206 | [0.7158, 0.7252] |
| MatchMaker | 0.7006 | [0.6959, 0.7054] |

## Reproduce

```bash
# Train all models and rebuild summary tables
bash paper/01_benchmark_p13/run_all.sh

# Or rebuild tables directly from archived predictions
cd paper/01_benchmark_p13
python build_test_auroc_table.py
python build_manuscript_table1.py
```
