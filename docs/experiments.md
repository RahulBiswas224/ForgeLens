# Experiments

Run these in order. Each command writes CSV tables to `results/tables/` and charts to `results/figures/`.
Replace `casia` with your dataset name.

| ID | Question | Command |
|---|---|---|
| Setup | Train the CNN | `python scripts/train.py --train-csv data/splits/casia/train.csv --val-csv data/splits/casia/val.csv` |
| Setup | Tune weight and thresholds on validation data | `python scripts/tune_fusion.py --val-csv data/splits/casia/val.csv` |
| E1 to E3 | How do ELA, noise, copy-move, classical, CNN and fusion compare? | `python scripts/evaluate.py --test-csv data/splits/casia/test.csv --name casia` |
| E4 | What does each module add? (ablation) | written by the same command, `casia_ablation.csv` |
| E5 | How robust is it to JPEG, resizing, blur and noise? | `python scripts/robustness.py --test-csv data/splits/casia/test.csv --name casia` |
| E6 | Does it work on a dataset it was not trained on? | `python scripts/cross_dataset.py --tests casia=data/splits/casia/test.csv comofod=data/splits/comofod/test.csv` |
| E7 | How well does the mask match the true edit? | compare `result.mask` with `mask_path` using `forgelens.metrics.mask_iou_dice` |
| E8 | How long does each stage take? | `python scripts/timing.py --csv data/splits/casia/test.csv --n 30` |
| E9 | Where does it fail, and why? | `python scripts/failure_cases.py --scores results/tables/casia_scores.csv --k 5` |

## Reading the results honestly

- **Thresholds come from the validation set.** `tune_fusion.py` never touches the test set.
- **Cross-dataset first.** A big drop from the in-dataset result to the other dataset is normal and
  worth reporting, not hiding.
- **AUC and F1 together.** AUC does not depend on a threshold, F1 shows what happens at the chosen one.
- **Failure cases need a reason.** `results/failure_cases/failure_cases.csv` has an empty `reason`
  column. Fill it in by hand after looking at each picture.
- **Fix the seed.** `train.py --seed 42` makes runs repeatable. Report the seed you used.

## Suggested tables for the report

1. Methods on the test set (accuracy, precision, recall, F1, AUC)
2. Ablation (AUC and F1 with each module removed)
3. Robustness (F1 for classical, CNN and fusion under each condition)
4. Cross-dataset (F1 and AUC per test set)
5. Timing (mean milliseconds per stage)
6. Failure cases (picture, score, reason)
