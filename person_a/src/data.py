# loading datasets, one-hot encoding, normalization, stratified k-fold
# (my data.py from HW4, changed a bit for the new datasets: parkinsons label
# is "Diagnosis", rice labels are strings, digits needs multiclass targets)

import csv
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                        "Final_Project_CMPSCI_589_Fall2026_Supporting_Files")
FILES = {"digits": "digits", "parkinsons": "parkinsons", "rice": "rice",
         "credit": "credit_approval",
         "cmc": os.path.join("..", "person_c", "data", "cmc")}   # EC2, Soham's file


def load_dataset(name):
    # columns ending in _cat get one-hot encoded, _num stay numeric.
    # label is the column called "label" ("Diagnosis" in parkinsons)
    path = os.path.join(DATA_DIR, FILES[name] + ".csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys())

    label = "Diagnosis" if "Diagnosis" in header else "label"
    # map labels to 0..C-1 in sorted order (rice is Cammeo/Osmancik, cmc is 1/2/3)
    raw = [r[label].strip() for r in rows]
    names = sorted(set(raw))
    y = np.array([names.index(v) for v in raw])

    cols = []    # list of 1D/2D arrays that get stacked at the end
    is_num = []  # remember which output columns need normalizing
    for col in header:
        if col == label:
            continue
        vals = [r[col].strip() for r in rows]
        # attr11 in credit is called _cat but it's a count (0-67). the assignment
        # says 6 numerical + 9 categorical, so treat it as numerical (k-NN does too)
        if col.endswith("_cat") and col != "attr11_cat":
            # note: category list comes from all rows, but that's just the list
            # of possible values, no statistics
            cats = sorted(set(vals))
            onehot = np.zeros((len(vals), len(cats)))
            for i, v in enumerate(vals):
                onehot[i, cats.index(v)] = 1.0
            cols.append(onehot)
            is_num += [False] * len(cats)
        else:
            cols.append(np.array([float(v) for v in vals]).reshape(-1, 1))
            is_num.append(True)

    X = np.hstack(cols)
    return X, y, np.array(is_num)


def fit_minmax(X_train, is_num):
    # only fit on the training folds so the test fold doesn't leak in
    lo = X_train.min(axis=0)
    hi = X_train.max(axis=0)
    # one-hot columns are already 0/1 -> leave them alone
    lo = np.where(is_num, lo, 0.0)
    hi = np.where(is_num, hi, 1.0)
    return lo, hi


def apply_minmax(X, lo, hi):
    rng = hi - lo
    rng[rng == 0] = 1.0   # constant column, avoid dividing by 0
    return (X - lo) / rng


def stratified_folds(y, k=5, seed=0):
    # split the indices of each class into k chunks, then fold i gets chunk i
    # of every class -> each fold keeps roughly the original class ratio
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    return [np.array(f) for f in folds]


def labels_to_Y(y, n_classes=2):
    # binary problems -> one output neuron with target 0/1
    if n_classes == 2:
        return y.reshape(-1, 1).astype(float)
    # multiclass (digits) -> one output neuron per class, one-hot target
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y
