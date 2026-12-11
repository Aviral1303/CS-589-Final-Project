# CS 589 Final Project

Requirements: Python 3, `numpy`, `matplotlib`. No ML libraries are used.
(`scikit-learn` was used once, only to export the Digits dataset to
`Final_Project_CMPSCI_589_Fall2026_Supporting_Files/digits.csv`.)

## Layout

```
src/                  shared code + algorithm implementations
  datasets.py         loads digits / parkinsons / rice / credit (one-hot for *_cat columns)
  cross_validation.py stratified 10-fold splits, seed 589 (shared by every algorithm)
  preprocessing.py    min-max scaling fitted on the training folds
  metrics.py          accuracy, macro-F1
  neural_network.py   Neural Network (Person A, from HW4)
  ensemble.py         EC3 majority-vote ensemble
experiments/          one runner per algorithm
results/metrics/      fold-level and summary CSVs
results/figures/      graphs
report/               report drafts
```

## Running

Run from the repository root:

```
python experiments/run_neural_network.py            # NN, all 4 datasets (~4 min on 8 cores)
python experiments/run_neural_network.py digits     # one dataset
python experiments/run_ensemble.py                  # EC3 (needs random_forest.py + knn.py)
python experiments/run_ensemble.py --nn-smoke       # EC3 pipeline test with 3 NNs
```

Note: `run_neural_network.py` rewrites `results/metrics/neural_network_*.csv`
with only the datasets passed on the command line.

## Shared model interface

Every algorithm module in `src/` exposes

```python
model = train_model(X_train, y_train, params, n_classes, seed)
model.predict(X)   # int labels 0..n_classes-1
```

where `X` is already min-max scaled. The ensemble depends on this signature.
