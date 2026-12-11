# Person A — fixes needed before submission

Review of `person_a/` against the assignment. The NN code itself is correct: backprop reproduces
the course example (J = 0.82098) and passes a numerical gradient check, and every saved result
reproduces when re-run. The items below are what's still missing or wrong.

## Required

### 1. Run the Neural Network on the EC2 dataset (CMC) — missing

EC2 needs more than one algorithm evaluated on the new dataset. There are no NN results for CMC
yet, and right now `data.py` can't load it.

- `person_a/src/data.py` line 11–12: add CMC to `FILES`. The file is at `person_c/data/cmc.csv`.
  Since `load_dataset` builds the path as `DATA_DIR + name + ".csv"`, this works:
  ```python
  FILES = {"digits": "digits", "parkinsons": "parkinsons", "rice": "rice",
           "credit": "credit_approval", "cmc": os.path.join("..", "person_c", "data", "cmc")}
  ```
- `person_a/src/data.py` line 27: CMC labels are 1/2/3, so `int(float(v))` gives 1–3 and
  `labels_to_Y(y, 3)` crashes (index 3 out of range). Map every dataset's labels to 0..C-1 by
  replacing the try/except (lines 26–30) with:
  ```python
  names = sorted(set(raw))
  y = np.array([names.index(v) for v in raw])
  ```
  This gives exactly the same labels as before for digits, parkinsons, rice and credit, and
  0/1/2 for CMC. The folds then match the k-NN folds for CMC. (I tested both changes on a copy of
  `data.py`: existing labels are unchanged, CMC loads as 24 inputs / 3 classes, and the folds match
  k-NN's on all five datasets.)
- Run `python person_a/experiments/run_neural_network.py cmc`. This writes `nn_cmc_folds.csv`,
  `nn_cmc_summary.csv` and the CMC learning curve.
- Add a CMC section to `report/neural_network_notes.md`:
  - the hyperparameter table and the best setting
  - the learning curve and what it shows
  - a short comparison with k-NN on CMC (best k-NN: 0.5472 accuracy / 0.5201 macro-F1)

### 2. Credit: the notes don't match the code — wrong

`report/neural_network_notes.md` lines 25–26 say "Credit's 9 categorical attributes are one-hot
encoded (15 attributes → 68 inputs)". The code actually one-hot encodes **10** columns, because
`attr11_cat` ends in `_cat` (`data.py` line 38). That gives 5 numerical + 63 one-hot = 68 inputs.

`attr11` is an integer count (0–67), and the assignment says Credit has 6 numerical + 9
categorical attributes. So the assignment treats attr11 as numerical, and k-NN treats it that way
too. Pick one:

- **(Recommended)** Treat it as numerical so it matches the assignment and k-NN. Change
  `data.py` line 38 to `if col.endswith("_cat") and col != "attr11_cat":`. Then:
  - re-run `python person_a/experiments/run_neural_network.py credit`
  - update the Credit table, best setting, learning curve text and input count (46 instead of 68)
    in the notes
- Or keep the code and fix the text. Say that 10 columns (including attr11, with 23 values) are
  one-hot encoded, and give the reason for treating attr11 as categorical even though the
  assignment lists 6 numerical attributes.

### 3. Name the implementation owner — missing

The assignment says to "explicitly mention the student whose code was used". Replace "Person A"
with your actual name in:
- `report/neural_network_notes.md` line 9
- `person_a/README.md` lines 1, 13–15

### 4. Fill in the k-NN settings for the ensemble — missing

`person_a/experiments/run_ensemble.py` line 62 still has `None` for k-NN. Your ensemble min-max
scales the inputs, so use the best k under min-max scaling (from
`person_c/results/metrics/knn_<dataset>_folds.csv`):

```python
knn_params = {"digits": {"k": 3}, "parkinsons": {"k": 1}, "rice": {"k": 49}, "credit": {"k": 7}}[dataset]
```

## Strongly recommended

### 5. Learning curves have large spikes

The Rice curve jumps to J ≈ 0.31 around n ≈ 2300, against ≈ 0.16 everywhere else. The Credit
curve has several spikes between n = 160 and n = 230. Each point is a single training run with
α = 1.0, so one bad run shows up as a spike. The notes (line 111) call them "unlucky runs", but a
grader may read them as unstable training.

Fix: average a few runs per point. Replace `run_neural_network.py` lines 110–114 (inside the
`for n in range(...)` loop) with:

```python
        runs = []
        for s in range(5):
            net = make_net(X.shape[1], hidden, lam, C, seed=SEED + s)
            net.train(X_tr[:n], Y_tr[:n], alpha=ALPHA, epochs=EPOCHS,
                      batch_size=BATCH, seed=SEED + s)
            runs.append(net.instance_costs(X_te, Y_te).mean())
        Js.append(np.mean(runs))
        ns.append(n)
```

Then re-run the script for all datasets and update the learning-curve text and J values in the
notes (lines 100–111 and the interpretation bullets).

### 6. Overclaim in the Digits interpretation

Line 116 says "Width matters most: going from 16 to 32 to 64 hidden units helps each time". The
macro-F1 values are 0.9785 → 0.9812 → 0.9834, and the std is about ±0.013. The differences are
smaller than the fold-to-fold noise. Reword, e.g.: "Wider single layers are slightly better
(0.9785 → 0.9834), but the differences are within one std, so the width doesn't matter much as
long as λ ≤ 0.1."

## Minor / optional

7. **One-hot categories come from the whole dataset.** `data.py` lines 38–39 build the category
   list from all rows, including the test fold. The effect on results is negligible, but it
   breaks the group's "fit preprocessing on the training folds only" rule. Either build the
   categories from the training rows, or add one sentence to the report saying the category
   list (not any statistics) comes from the full dataset.
8. **The plotted J has no regularization term.** Your notes explain this. Also say it on the
   graph's y-axis label (e.g. "J on test set (without regularization)"), so it's clear in the
   report too.
9. **`--nn-smoke` is a test-only mode.** It's `run_ensemble.py` lines 5, 35, 48–53 and the name
   switch on line 94. You can remove it before making the submission zip.
