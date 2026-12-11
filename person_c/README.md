# Person C — k-NN (EC1) and CMC dataset (EC2)

k-NN implementation: Soham Sinha (HW1), changed so the vote works for more than two classes.

Needs Python 3 with numpy and matplotlib. Run from the repository root:

```
python person_c/experiments/run_knn.py              # all 5 datasets, ~1.5 min
python person_c/experiments/run_knn.py rice credit  # only some datasets
```

It runs stratified 10-fold CV (seed 589, same folds as person_a) for k = 1, 3, ..., 51 with
no scaling / min-max / z-score on the numerical attributes, prints mean ± std of accuracy,
macro-F1 and training accuracy for every setting, and marks the best one (highest mean macro-F1).

- `src/knn.py` — k-NN, plus `train_model()` for the EC3 ensemble
- `src/utils.py` — loading, stratified folds, scaling, one-hot encoding, accuracy, macro-F1
- `experiments/run_knn.py` — the experiments
- `data/cmc.csv` — EC2 dataset: UCI Contraceptive Method Choice
  (https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice), header row added
- `results/metrics/knn_<dataset>_folds.csv` — accuracy and F1 of every fold and setting
- `results/figures/knn_<dataset>.png` — accuracy / F1 / training accuracy vs k for the best scaling
- `report/knn_notes.md` — results tables and discussion for the report

Best k under min-max scaling, for the ensemble: digits 3, parkinsons 1, rice 49, credit 7.
