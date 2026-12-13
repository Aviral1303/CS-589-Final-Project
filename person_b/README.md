# Person B — Random Forest and Extra Trees (EC4)

Aryaman Goenka. The Random Forest and its decision tree are my HW3 code; Extra Trees is new for EC4.

Needs Python 3 with numpy and matplotlib. Run from the repository root:

```
python person_b/experiments/run_random_forest.py          # all 5 datasets, ~1.5 min on 11 cores
python person_b/experiments/run_random_forest.py rice     # only some datasets
python person_b/experiments/run_extra_trees.py            # EC4, the 4 required datasets, ~1.5 min
```

Both run stratified 10-fold CV (seed 589, same folds as person_a and person_c) for
ntree = 1, 5, 10, 25, 50, 100 crossed with minimum_size_for_split = 1, 10, 20, print the
mean ± std of accuracy and macro-F1 for every setting, and mark the best one (highest mean macro-F1).

- `src/decision_tree.py` — decision tree (Information Gain) with numerical and categorical attributes
- `src/random_forest.py` — bootstrap, forest, majority vote, plus `train_model()` for the EC3 ensemble
- `src/extra_trees.py` — EC4: random split thresholds, no bootstrap
- `src/helpers.py` — loading, stratified folds, accuracy, macro-F1
- `experiments/` — the two runners
- `results/metrics/<rf|et>_<dataset>_folds.csv` — accuracy and F1 of every fold and setting
- `results/metrics/<rf|et>_<dataset>_summary.csv` — mean and std per setting, best one marked
- `results/figures/<rf|et>_<dataset>.png` — accuracy and macro-F1 against ntree for the best minimum size
- `report/random_forest_notes.md` — results tables and discussion for the report

Best Random Forest settings, used by the ensemble: digits ntree 50 / min size 1,
parkinsons 100 / 10, rice 50 / 20, credit 50 / 1.
