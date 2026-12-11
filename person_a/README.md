# CS 589 Final Project — Person A (Neural Network + EC3 ensemble)

Requirements: Python 3, `numpy`, `matplotlib`. No ML libraries are used.
(`scikit-learn` was used once, only to export the Digits dataset to
`Final_Project_CMPSCI_589_Fall2026_Supporting_Files/digits.csv`.)

## Layout

Everything below lives in `person_a/`. The datasets are read from
`../Final_Project_CMPSCI_589_Fall2026_Supporting_Files/`.

```
src/                  Person A's code
  data.py             loading + one-hot, min-max scaling, stratified folds (Person A, from HW4)
  neural_network.py   Neural Network (Person A, from HW4)
  ensemble.py         EC3 majority-vote ensemble
experiments/          one runner per algorithm
results/metrics/      fold-level and summary CSVs
results/figures/      graphs
report/               report drafts
```

## Running

Run from the repository root (paths resolve relative to the scripts, so any folder works):

```
python person_a/experiments/run_neural_network.py            # NN, all 4 datasets (a few minutes on 8 cores)
python person_a/experiments/run_neural_network.py digits     # one dataset
python person_a/experiments/run_ensemble.py                  # EC3 (needs random_forest.py + knn.py)
python person_a/experiments/run_ensemble.py --nn-smoke       # EC3 pipeline test with 3 NNs
```

All algorithms use `stratified_folds(y, k=10, seed=589)` from `src/data.py`
so every algorithm sees the same folds. F1 is macro-F1.

## Shared model interface

Every algorithm module (NN here; RF and k-NN from Persons B and C) exposes

```python
model = train_model(X_train, y_train, params, n_classes, seed)
model.predict(X)   # int labels 0..n_classes-1
```

where `X` is already min-max scaled. The ensemble depends on this signature.
