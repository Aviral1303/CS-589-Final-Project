# CS 589 Final Project

Aviral Poddar, Aryaman Goenka, Soham Sinha.

We compare our own semester implementations on the four project datasets (Digits, Parkinson's,
Rice, Credit Approval) and on a fifth one we picked (CMC, extra credit #2). No ML libraries are
used, only numpy and matplotlib.

| Folder | Who | What |
|---|---|---|
| `person_a/` | Aviral Poddar | Neural Network (HW4), EC3 ensemble of NN + Random Forest + k-NN |
| `person_b/` | Aryaman Goenka | Random Forest (HW3), EC4 Extra Trees |
| `person_c/` | Soham Sinha | k-NN (HW1, EC1), CMC dataset (EC2, `person_c/data/cmc.csv`) |
| `report/` | everyone | `main.tex` / `main.pdf` and the script that builds its tables |
| `Final_Project_CMPSCI_589_Fall2026_Supporting_Files/` | | the four datasets (`digits.csv` is sklearn's `load_digits` saved as a csv) |

## How to run

Needs Python 3 with numpy and matplotlib (`pip install numpy matplotlib`). Run everything from
this folder (the repository root). All scripts use stratified 10-fold CV with seed 589, so every
algorithm is tested on exactly the same folds and the results are reproducible.

```
python person_a/experiments/run_neural_network.py   # NN, 12 settings x 5 datasets + learning curves (~4 min)
python person_b/experiments/run_random_forest.py    # Random Forest, 18 settings x 5 datasets (~1.5 min)
python person_b/experiments/run_extra_trees.py      # EC4 Extra Trees, 4 datasets (~1.5 min)
python person_c/experiments/run_knn.py              # EC1 k-NN, 78 settings x 5 datasets (~1.5 min)
python person_a/experiments/run_ensemble.py         # EC3 ensemble, 4 datasets (~30 s)
```

- Each runner accepts dataset names to run only some of them, e.g.
  `python person_c/experiments/run_knn.py rice credit`.
  The names are `digits parkinsons rice credit cmc`.
- Run the NN before the ensemble: the ensemble reads the best NN setting from
  `person_a/results/metrics/nn_<dataset>_summary.csv`.
- Times are on an 11-core laptop. The runners use `multiprocessing`, so they are slower on fewer cores.
- Each runner prints mean ± std of accuracy and macro-F1 for every setting and marks the best one
  (highest mean macro-F1). Fold-level results go to `person_*/results/metrics/`, graphs to
  `person_*/results/figures/`.

## Report

```
python report/make_tables.py    # rebuilds report/tables/*.tex from the result csvs
cd report && tectonic main.tex  # or pdflatex main.tex
```

The report loads its figures from the `person_*/results/figures/` folders, so build it from
inside this repository. Each person's folder also has a `README.md` and the longer notes the
report was written from (`person_*/report/*.md`).
